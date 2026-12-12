"""
summarize_rx.py - X5 RX ablation on XRF55 (cross-user, 14 classes, norm 'sample').

R1 (retrained with fewer RX): <rx_root>/rx<k...>/sample/xrf55_user_c<f>_<model>, the 3-RX reference is X1
    (<x1_root>/sample/xrf55_user_c<f>_<model>, not rerun).
    Table: accuracy (mean ± std over folds) on test and zero-shot scenes 2-4 (all scenes pooled) per RX set, and
    Δ vs 3 RX (paired per fold, mean ± std of the differences); '1 RX (mean)' = mean of the 1-RX sets per fold.
R2 (RX lost at test time, no retraining): <rx_root>/rx_drop_summary.md of eval_rx_drop.py is appended if present.
Output: <rx_root>/summary_rx.md

Usage: python analysis/summarize_rx.py [--rx_root results/v7/xrf55/rx_ablation] [--x1_root results/v7/xrf55/cross_user]
"""

import argparse
import os
import re

import numpy as np

from summarize_folds import fmt_ms
from summarize_xrf55 import SCENES, read_split

RUN = re.compile(r"^xrf55_user_c(\d+)_(.+)$")


def accs(run):
    """(test acc, scenes 2-4 pooled acc or None) of one run."""
    t, p, _, _ = read_split(run, "test")
    ok = [read_split(run, s) for s in SCENES]
    ok = [r[1] == r[0] for r in ok if r is not None]
    return float(np.mean(p == t)), float(np.concatenate(ok).mean()) if ok else None


def runs_in(d):
    """{(model, fold): (test, scenes)} of the runs in <d> (a norm folder)."""
    out = {}
    for name in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        m = RUN.match(name)
        if m and os.path.exists(os.path.join(d, name, "test", "predictions.csv")):
            out[(m.group(2), int(m.group(1)))] = accs(os.path.join(d, name))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rx_root", default=os.path.join("results", "v7", "xrf55", "rx_ablation"))
    ap.add_argument("--x1_root", default=os.path.join("results", "v7", "xrf55", "cross_user"))
    ap.add_argument("--models", nargs="+", default=["wiformer_v6", "resnet1d", "cnn_gru"])
    args = ap.parse_args()

    sets = {"012": runs_in(os.path.join(args.x1_root, "sample"))}
    for d in sorted(os.listdir(args.rx_root)) if os.path.isdir(args.rx_root) else []:
        if re.fullmatch(r"rx[0-2]{1,2}", d):
            sets[d[2:]] = runs_in(os.path.join(args.rx_root, d, "sample"))
    order = sorted(sets, key=lambda s: (-len(s), s))                   # 012, then 2-RX, then 1-RX sets
    one = [s for s in order if len(s) == 1]

    lines = ["# X5 R1: XRF55 cross-user with fewer RX (retrained), norm sample\n"]
    for col, idx in (("Test", 0), ("Zero-shot scenes 2-4 (pooled)", 1)):
        lines += [f"## {col}\n", "| Model | RX | Folds | Accuracy | Δ vs 3 RX (paired) |", "|---|---|---|---|---|"]
        for m in args.models:
            ref = {f: v[idx] for (mm, f), v in sets["012"].items() if mm == m and v[idx] is not None}
            per = {}
            for s in order:
                per[s] = {f: v[idx] for (mm, f), v in sets[s].items() if mm == m and v[idx] is not None}
            if len(one) > 1:                                           # mean of the 1-RX sets, folds present in all
                common = set.intersection(*(set(per[s]) for s in one))
                per["1 RX (mean)"] = {f: np.mean([per[s][f] for s in one]) for f in common}
            for s, v in per.items():
                if not v:
                    continue
                folds = sorted(v)
                paired = [f for f in folds if f in ref]
                delta = fmt_ms([v[f] - ref[f] for f in paired]) if s != "012" and paired else "-"
                label = s if s.startswith("1 RX") else ",".join(s)
                lines.append(f"| {m} | {label} | {','.join(map(str, folds))} | {fmt_ms([v[f] for f in folds])} | {delta} |")
        lines.append("")
    lines.append("Accuracy (%), mean ± sample std over folds; 3 RX = X1 runs (not retrained). "
                 "Δ: per-fold difference to 3 RX, folds present in both.")
    r2 = os.path.join(args.rx_root, "rx_drop_summary.md")
    if os.path.exists(r2):
        lines += ["\n" + open(r2, encoding="utf-8").read().replace("# X5 R2", "## X5 R2")]
    text = "\n".join(lines)
    print(text)
    os.makedirs(args.rx_root, exist_ok=True)
    with open(os.path.join(args.rx_root, "summary_rx.md"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"\nsaved {os.path.join(args.rx_root, 'summary_rx.md')}")


if __name__ == "__main__":
    main()
