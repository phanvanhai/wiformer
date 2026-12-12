"""
SSHAR-ESP cross-position (4 folds, --split_mode position): WiFormer and baselines in one table.

Fold f holds out positions POSITION_FOLDS[f] = (1,3), (2,4), (5,7), (6,8) of every subject as test.
Run folders sshar_esp_position_c<fold>_<model> (model = full for WiFormer, or resnet1d / cnn_gru / that / amcs)
are searched recursively under --root; folders whose path contains 'minmax' are skipped (z-score only).

Per model, mean ± sample std over the folds found: accuracy on the 6 actions, accuracy on 7 classes,
macro-F1 on 7 classes (test/predictions.csv), best val accuracy, params (metrics.json); then the 6-action
accuracy per fold with the gap of WiFormer to the best baseline of that fold.
Output: <root>/summary_position.{md,csv}

Usage:
  python analysis/summarize_position.py [--root results/v7/sshar/cross_position]
"""

import argparse
import csv
import json
import os
import re

import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (datasets, models)
from datasets import POSITION_FOLDS
from summarize_baselines import macro_f1
from summarize_folds import STATIC, fmt_ms, read_preds

MODELS = [("full", "WiFormer"), ("cnn_gru", "CNN-GRU"), ("resnet1d", "ResNet1D"), ("that", "THAT"),
          ("amcs", "AMCS-TCN")]


def find_position_runs(root):
    pat = re.compile(r"^sshar_esp_position_c(\d+)_(.+)$")
    runs = {m: {} for m, _ in MODELS}
    for dirpath, dirnames, _ in os.walk(root):
        if "minmax" in dirpath.replace("\\", "/").split("/"):
            continue
        for d in dirnames:
            m = pat.match(d)
            path = os.path.join(dirpath, d)
            if m and m.group(2) in runs and os.path.exists(os.path.join(path, "test", "predictions.csv")):
                fold = int(m.group(1))
                if fold in runs[m.group(2)]:
                    print(f"warning: two runs for {m.group(2)} fold {fold}, using {path}")
                runs[m.group(2)][fold] = path
    return runs


def collect(runs):
    out = {"folds": sorted(runs), "a6": [], "a7": [], "f1": [], "val": [], "params": None}
    for f in out["folds"]:
        t, p = read_preds(runs[f])
        act = t != STATIC
        out["a6"].append(np.mean(p[act] == t[act]))
        out["a7"].append(np.mean(p == t))
        out["f1"].append(macro_f1(t, p))
        mpath = os.path.join(runs[f], "metrics.json")
        if os.path.exists(mpath):
            m = json.load(open(mpath))
            if m.get("best_val_acc") is not None:
                out["val"].append(m["best_val_acc"])
            out["params"] = m.get("total_params", out["params"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/v7/sshar/cross_position")
    args = ap.parse_args()

    runs = find_position_runs(args.root)
    res = {m: collect(r) for m, r in runs.items() if r}
    if not res:
        raise SystemExit(f"no sshar_esp_position_c<f>_<model> runs under {args.root}")
    n_folds = len(POSITION_FOLDS)

    L = ["# SSHAR-ESP, cross-position (z-score per sample)", "",
         "Test positions per fold: " + ", ".join(f"{f}: {p}" for f, p in enumerate(POSITION_FOLDS)) +
         " (every subject); rest train:val = 3:1. Mean ± sample std over the folds.", "",
         "| Model | Folds | 6 actions | 7 classes | Macro-F1 7 classes | Val acc | Params |",
         "|---|---|---|---|---|---|---|"]
    rows = []
    for m, name in MODELS:
        if m not in res:
            continue
        r = res[m]
        val = fmt_ms(np.asarray(r["val"]) / (100 if r["val"] and max(r["val"]) > 1 else 1)) if r["val"] else "-"
        params = f"{r['params'] / 1e6:.2f} M" if r["params"] else "-"
        missing = [f for f in range(n_folds) if f not in r["folds"]]
        folds = ",".join(map(str, r["folds"])) + (f" (missing {missing})" if missing else "")
        L.append(f"| {name} | {folds} | {fmt_ms(r['a6'])} | {fmt_ms(r['a7'])} | {fmt_ms(r['f1'])} | {val} | {params} |")
        rows.append({"model": name, "folds": folds, "acc6": fmt_ms(r["a6"]), "acc7": fmt_ms(r["a7"]),
                     "f1_7": fmt_ms(r["f1"]), "val": val, "params": r["params"]})

    L += ["", "## 6-action accuracy per fold", "",
          "| Model | " + " | ".join(f"F{f} {POSITION_FOLDS[f]}" for f in range(n_folds)) + " |",
          "|---|" + "---|" * n_folds]
    per_fold = {m: dict(zip(r["folds"], r["a6"])) for m, r in res.items()}
    for m, name in MODELS:
        if m in per_fold:
            L.append(f"| {name} | " + " | ".join(f"{100 * per_fold[m][f]:.2f}" if f in per_fold[m] else "-"
                                                for f in range(n_folds)) + " |")
    if "full" in per_fold and len(per_fold) > 1:
        gaps = []
        for f in range(n_folds):
            base = [per_fold[m][f] for m in per_fold if m != "full" and f in per_fold[m]]
            gaps.append(f"{100 * (per_fold['full'][f] - max(base)):+.1f}" if f in per_fold["full"] and base else "-")
        L.append("| WiFormer − best baseline | " + " | ".join(gaps) + " |")

    md = "\n".join(L) + "\n"
    print(md)
    with open(os.path.join(args.root, "summary_position.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    with open(os.path.join(args.root, "summary_position.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.join(args.root, "summary_position.md"))


if __name__ == "__main__":
    main()
