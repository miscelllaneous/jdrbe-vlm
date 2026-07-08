#!/usr/bin/env python3
"""
判定:
  - かな (ひらがな U+3040-309F / カタカナ U+30A0-30FF, 半角カナ U+FF66-FF9D) は 日本語特有
  - 漢字 (CJK統合 U+4E00-9FFF, 拡張A U+3400-4DBF) は 日中共有
  - ラテン [A-Za-z] は 英語
  → 出力単位の言語ラベル: (かな>=5% かつ かな+漢字>=30%) → ja / 漢字>=30% → zh / ラテン>=50% → en / それ以外 → other

セグメント:
  - full  : 出力全体
  - think : <think>…</think> の思考部 (think モードのみ非空)
  - post  : 思考後の本文

出力: results/lang_ratio.csv  (1行 = model×lang×mode×seg, 全 seed の全出力をプール平均)

使い方 (release root から):
  python -m src.lang_ratio                # subdir=vision
  python -m src.lang_ratio --subdir text  # 画像なし ablation
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.analyze import split_think
from src.data import load_answers

from src.cell_utils import CELL_RE, EXCLUDE_MODELS
from src.paths import ANSWERS_CSV, OUTPUTS_DIR


def _is_kana(o: int) -> bool:
    return 0x3040 <= o <= 0x30FF or 0xFF66 <= o <= 0xFF9D


def _is_han(o: int) -> bool:
    return 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF


def _is_latin(o: int) -> bool:
    return 0x41 <= o <= 0x5A or 0x61 <= o <= 0x7A


def char_counts(text: str) -> tuple[int, int, int]:
    """(kana, han, latin) の文字数を返す。"""
    kana = han = latin = 0
    for ch in text:
        o = ord(ch)
        if _is_kana(o):
            kana += 1
        elif _is_han(o):
            han += 1
        elif _is_latin(o):
            latin += 1
    return kana, han, latin


def label_output(kana_f: float, han_f: float, latin_f: float) -> str:
    if kana_f >= 0.05 and (kana_f + han_f) >= 0.30:
        return "ja"
    if han_f >= 0.30:
        return "zh"
    if latin_f >= 0.50:
        return "en"
    return "other"


def analyze_segment(text: str) -> tuple[float, float, float, str, int] | None:
    """1出力1セグメントの (kana_f, han_f, latin_f, label, classified_total)。
    分類対象文字が無ければ None。"""
    kana, han, latin = char_counts(text)
    tot = kana + han + latin
    if tot == 0:
        return None
    kf, hf, lf = kana / tot, han / tot, latin / tot
    return kf, hf, lf, label_output(kf, hf, lf), tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--outputs",
        default=None,
        help="cell 群の親ディレクトリ。未指定なら .env の OUTPUTS_DIR / 既定の <repo>/outputs",
    )
    ap.add_argument("--glob", default="*_seed*")
    ap.add_argument("--results", default="results")
    ap.add_argument("--subdir", default="vision")
    args = ap.parse_args()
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

    # group key = (model, lang, mode, seg) -> 集計器
    SEGMENTS = ("full", "think", "post")
    acc: dict[tuple, dict] = {}

    def bump(model, lang, mode, seg, res):
        kf, hf, lf, label, tot = res
        key = (model, lang, mode, seg)
        a = acc.setdefault(
            key,
            {
                "n": 0,
                "kana": 0.0,
                "han": 0.0,
                "latin": 0.0,
                "ja": 0,
                "zh": 0,
                "en": 0,
                "other": 0,
                "chars": 0,
            },
        )
        a["n"] += 1
        a["kana"] += kf
        a["han"] += hf
        a["latin"] += lf
        a[label] += 1
        a["chars"] += tot

    n_cells = 0
    for cell in sorted(outputs.glob(args.glob)):
        if not cell.is_dir():
            continue
        m = CELL_RE.match(cell.name)
        if not m or m["model"] in EXCLUDE_MODELS:
            continue
        sub = cell / args.subdir
        if not sub.is_dir():
            continue
        n_cells += 1
        model, lang, mode = m["model"], m["lang"], m["mode"]
        for year, num in answers:
            f = sub / str(year) / f"{num}.txt"
            if not f.exists():
                continue
            text = f.read_text(errors="replace")
            think_text, post_text = split_think(text)
            for seg, seg_text in (
                ("full", text),
                ("think", think_text),
                ("post", post_text),
            ):
                if not seg_text:
                    continue
                res = analyze_segment(seg_text)
                if res is not None:
                    bump(model, lang, mode, seg, res)

    cols = [
        "model",
        "lang",
        "mode",
        "seg",
        "n_outputs",
        "kana_frac",
        "han_frac",
        "latin_frac",
        "ja_frac",
        "zh_frac",
        "en_frac",
        "other_frac",
        "mean_chars",
    ]
    out = results_dir / f"lang_ratio{suffix}.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for (model, lang, mode, seg), a in sorted(acc.items()):
            n = a["n"]
            if n == 0:
                continue
            w.writerow(
                {
                    "model": model,
                    "lang": lang,
                    "mode": mode,
                    "seg": seg,
                    "n_outputs": n,
                    "kana_frac": round(a["kana"] / n, 4),
                    "han_frac": round(a["han"] / n, 4),
                    "latin_frac": round(a["latin"] / n, 4),
                    "ja_frac": round(a["ja"] / n, 4),
                    "zh_frac": round(a["zh"] / n, 4),
                    "en_frac": round(a["en"] / n, 4),
                    "other_frac": round(a["other"] / n, 4),
                    "mean_chars": round(a["chars"] / n, 1),
                }
            )
    print(f"cells scanned : {n_cells}")
    print(f"rows written  : {len(acc)}")
    print(f"wrote         : {out}")


if __name__ == "__main__":
    main()
