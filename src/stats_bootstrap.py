"""All-seed paired-difference significance for the JDRBE within-model contrasts.

For each within-model contrast (vision vs text / reasoning on vs off / language vs
Japanese baseline), using all available seeds:
  * effect size  : mean over questions of each question's seed-averaged difference;
  * 95% CI       : question-level paired bootstrap with BCa;
  * p-value      : sign-flip permutation test on the per-question differences;
  * significance : Benjamini-Hochberg (FDR<0.05) within each of the 3 axis
                   families (image / reasoning / language).

Input : results/question_correctness_matrix.csv  (de-identified per-question grid)
Output: results/stats_paired_bootstrap.csv

Usage:  python -m src.stats_bootstrap
        STATS_NPERM=1000000 STATS_WORKERS=32 python -m src.stats_bootstrap
"""

from __future__ import annotations

import csv
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.random import SeedSequence, default_rng
from scipy.stats import norm

from src.cell_utils import (
    ADOPT_MODELS,
    CELL_RE,
    EXCLUDE_MODELS,
    bh_adjust,
    eff_mode,
)

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "results" / "question_correctness_matrix.csv"
OUT = ROOT / "results" / "stats_paired_bootstrap.csv"
ADOPT = ADOPT_MODELS

# Resampling sizes and parallelism. Override via environment for heavy runs, e.g.
#   STATS_NPERM=1000000 STATS_WORKERS=32 python -m src.stats_bootstrap
NBOOT = int(os.environ.get("STATS_NBOOT", "10000"))
NPERM = int(os.environ.get("STATS_NPERM", "1000000"))
PERM_CHUNK = int(
    os.environ.get("STATS_PERM_CHUNK", "50000")
)  # permutations per batch (caps memory)
WORKERS = (
    int(os.environ.get("STATS_WORKERS", "0")) or None
)  # 0/unset => all CPUs; 1 => serial
SEED = 0
# Reporting sub-families (reasoning-mode split) and the 3 axis families used for BH.
FAMILY_ORDER = [
    "image_think",
    "image_nothink",
    "reasoning",
    "lang_think",
    "lang_nothink",
]
AXIS = {
    "image_think": "image",
    "image_nothink": "image",
    "reasoning": "reasoning",
    "lang_think": "language",
    "lang_nothink": "language",
}


def load_matrix(path: Path) -> dict:
    """data[(base, lang, eff_mode, subdir)][(year, num)][seed] = bool correct (scorable only)."""
    data: dict = defaultdict(lambda: defaultdict(dict))
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            m = CELL_RE.match(r["model"])
            if not m or m["model"] in EXCLUDE_MODELS or r["scorable"] != "1":
                continue
            key = (m["model"], m["lang"], eff_mode(m["model"], m["mode"]), r["mode"])
            data[key][(r["year"], r["num"])][int(m["seed"])] = r["correct"] == "True"
    return data


def build_deltas(A: dict, B: dict):
    """Per-question seed-level deltas (A-B) over common questions/seeds.

    Returns (D, kq, dq):
      D  : (n_q, kmax) seed-level deltas, zero-padded (pad cols are never indexed).
      kq : (n_q,) actual seed count per question (variable cluster size allowed).
      dq : (n_q,) per-question delta averaged over that question's actual seeds.
    """
    tmp, kq = [], []
    for q in sorted(set(A) & set(B)):
        seeds = sorted(set(A[q]) & set(B[q]))
        if not seeds:
            continue
        tmp.append([int(A[q][s]) - int(B[q][s]) for s in seeds])
        kq.append(len(seeds))
    if not tmp:
        return None
    n, kmax = len(tmp), max(kq)
    D = np.zeros((n, kmax))
    for i, d in enumerate(tmp):
        D[i, : len(d)] = d
    dq = np.array([np.mean(d) for d in tmp])
    return D, np.array(kq), dq


def bca_ci(T: float, Tb: np.ndarray, dq: np.ndarray):
    """Bias-corrected & accelerated 95% interval from a bootstrap distribution Tb.

    z0 uses a tie-corrected (mid-p) proportion because the bootstrap statistic is
    discrete (means of +/-1/k deltas), so a non-trivial mass can equal T exactly;
    a strict ``Tb < T`` would bias the bias-correction. Falls back to a plain
    percentile interval when n < 2 (jackknife undefined) or the proportion is
    degenerate.
    """
    n = len(dq)
    lt = float(np.mean(Tb < T - 1e-12))
    eq = float(np.mean(np.abs(Tb - T) <= 1e-12))
    prop = lt + 0.5 * eq  # mid-p tie correction
    if n < 2 or prop <= 0 or prop >= 1:  # degenerate -> plain percentile
        return tuple(np.percentile(Tb, [2.5, 97.5]))
    z0 = norm.ppf(prop)
    S = dq.sum()
    jk = (S - dq) / (n - 1)  # leave-one-question-out means (jackknife)
    d = jk.mean() - jk
    denom = 6.0 * (np.sum(d**2) ** 1.5)
    a = float(np.sum(d**3) / denom) if denom != 0 else 0.0

    def adj(z):
        den = 1 - a * (z0 + z)
        if abs(den) < 1e-6:  # guard acceleration blow-up
            den = 1e-6 if den >= 0 else -1e-6
        return norm.cdf(z0 + (z0 + z) / den)

    a1, a2 = adj(norm.ppf(0.025)), adj(norm.ppf(0.975))
    return tuple(np.percentile(Tb, [100 * a1, 100 * a2]))


def _bootstrap_perm(arg):
    """Worker (top-level / picklable) for one contrast: BCa 95% CI + sign-flip
    permutation p. Single-stage (question-level) paired item bootstrap — each
    question's seed-mean delta dq already carries the seed noise, so resampling the
    n questions alone gives the correct variance; CI and permutation use the same
    dq. The permutation is chunked so memory stays bounded at large NPERM.

    arg = (dq, kq, seedseq, nboot, nperm, chunk). Returns
    (T, lo, hi, p, fav, n, kmax, is_deterministic).
    """
    dq, kq, seedseq, nboot, nperm, chunk = arg
    rng = default_rng(seedseq)
    dq = np.asarray(dq, float)
    kq = np.asarray(kq)
    n = dq.size
    T = float(dq.mean())

    # question-level bootstrap CI
    qi = rng.integers(0, n, size=(nboot, n))
    lo, hi = bca_ci(T, dq[qi].mean(axis=1), dq)

    # sign-flip permutation (two-sided), in batches of `chunk`
    thresh = abs(T) - 1e-12
    cnt = done = 0
    while done < nperm:
        b = min(chunk, nperm - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(b, n))
        cnt += int(np.sum(np.abs((signs * dq).mean(axis=1)) >= thresh))
        done += b
    p = (1 + cnt) / (nperm + 1)

    fav = "+" if T > 0 else "-" if T < 0 else "0"
    kmax = int(kq.max()) if kq.size else 0
    return T, lo, hi, p, fav, n, kmax, int(np.all(kq == 1))


def collect_contrasts(data: dict) -> list:
    """Per-model contrasts with their per-question deltas, grouped into reporting
    sub-families (the BH unit is the 3 axis families; see apply_bh_and_write)."""
    specs: list = []
    models = sorted({k[0] for k in data})

    def add(bh_fam, orig_fam, model, a_key, b_key, has_jp):
        if has_jp and model not in ADOPT:
            return
        A, B = data.get(a_key), data.get(b_key)
        if not A or not B or not (set(A) & set(B)):
            return
        packed = build_deltas(A, B)
        if packed is None:
            return
        _, kq, dq = packed
        specs.append(
            {
                "bh_family": bh_fam,
                "family": orig_fam,
                "model": model,
                "dq": dq,
                "kq": kq,
            }
        )

    for model in models:
        for lang in ("jp", "en", "enjp"):
            for mode in ("think", "nothink"):
                add(
                    f"image_{mode}",
                    f"image_{lang}_{mode}",
                    model,
                    (model, lang, mode, "vision"),
                    (model, lang, mode, "text"),
                    lang in ("jp", "enjp"),
                )
            add(
                "reasoning",
                f"reasoning_{lang}",
                model,
                (model, lang, "think", "vision"),
                (model, lang, "nothink", "vision"),
                lang in ("jp", "enjp"),
            )
        for mode in ("think", "nothink"):
            for other in ("en", "enjp"):
                add(
                    f"lang_{mode}",
                    f"lang_{other}-jp_{mode}",
                    model,
                    (model, other, mode, "vision"),
                    (model, "jp", mode, "vision"),
                    True,
                )
    return specs


def run_tests(specs: list) -> dict:
    """Run every contrast in parallel across CPUs. Each contrast gets an independent,
    reproducible seed from SeedSequence(SEED).spawn, so results are byte-identical
    regardless of the worker count or platform."""
    seeds = SeedSequence(SEED).spawn(len(specs))
    args = [
        (s["dq"], s["kq"], seeds[i], NBOOT, NPERM, PERM_CHUNK)
        for i, s in enumerate(specs)
    ]
    if WORKERS == 1:
        results = [_bootstrap_perm(a) for a in args]
    else:
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            results = list(pool.map(_bootstrap_perm, args, chunksize=1))

    families: dict = defaultdict(list)
    for s, (T, lo, hi, p, fav, n, kmax, is_det) in zip(specs, results):
        families[s["bh_family"]].append(
            {
                "bh_family": s["bh_family"],
                "family": s["family"],
                "model": s["model"],
                "n_q": n,
                "seeds": kmax,
                "is_det": is_det,
                "eff_pp": 100 * T,
                "ci_lo_pp": 100 * lo,
                "ci_hi_pp": 100 * hi,
                "p_perm": p,
                "fav": fav,
            }
        )
    return families


def apply_bh_and_write(families: dict) -> list:
    """BH within each of the 3 axis families (image/reasoning/language) on the
    permutation p; write CSV; print a summary by reporting sub-family."""
    out = []
    by_axis = defaultdict(list)
    for fam in FAMILY_ORDER:
        for it in families[fam]:
            by_axis[AXIS[fam]].append(it)
    for ax, items in by_axis.items():
        for it, pa in zip(items, bh_adjust([it["p_perm"] for it in items])):
            it["axis"] = ax
            it["p_bh"] = pa
            it["sig_bh"] = int(pa < 0.05)
            out.append(it)

    print("BH within 3 axis families (image / reasoning / language)")
    print(f"{'sub-family':16s}{'n':>4}{'sig(+/-)':>12}{'  deterministic(1-seed)':>24}")
    print("-" * 60)
    det_total = 0
    for fam in FAMILY_ORDER:
        items = families[fam]
        sig = [it for it in items if it["sig_bh"]]
        sp = sum(1 for it in sig if it["fav"] == "+")
        sm = sum(1 for it in sig if it["fav"] == "-")
        det = sum(1 for it in items if it["is_det"])
        det_total += det
        print(
            f"{fam:16s}{len(items):>4}{f'{len(sig)}(+{sp}/-{sm})':>12}{det:>10} of {len(items)}"
        )
    print("-" * 60)
    print(
        f"TOTAL sig: {sum(it['sig_bh'] for it in out)}   deterministic(McNemar-equiv): {det_total}"
    )

    cols = [
        "axis",
        "bh_family",
        "family",
        "model",
        "n_q",
        "seeds",
        "is_det",
        "eff_pp",
        "ci_lo_pp",
        "ci_hi_pp",
        "p_perm",
        "p_bh",
        "sig_bh",
        "fav",
    ]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(out, key=lambda r: (r["axis"], r["family"], r["p_bh"])):
            w.writerow(
                {k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in cols}
            )
    print(f"wrote {OUT.relative_to(ROOT)} ({len(out)} tests)")
    return out


def main() -> None:
    print(
        f"NPERM={NPERM:,}  NBOOT={NBOOT:,}  workers={WORKERS or 'all CPUs'}  chunk={PERM_CHUNK:,}"
    )
    data = load_matrix(MATRIX)
    specs = collect_contrasts(data)
    families = run_tests(specs)
    apply_bh_and_write(families)


if __name__ == "__main__":
    main()
