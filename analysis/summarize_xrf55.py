"""
XRF55 summary (X1 cross-user / X2 repeat / X4 all55): every model x normalisation, one root.

Runs (main.py --run_dir): <root>/<norm>/xrf55_user_c<fold>_<model>  or  <root>/<norm>/xrf55_repeat_<model>
  <run>/test/predictions.csv, <run>/scene{2,3,4}/predictions.csv, <run>/<split>/samples.csv (subject of every row),
  <run>/xrf55_split.json (subjects of each split), <run>/metrics.json

Table 1, test set (mean ± sample std over folds): accuracy, macro-F1, best val accuracy, params, GFLOPs / sample,
  training time.
Table 2, zero-shot scenes 2-4 (new environment, no retraining): accuracy per scene and all scenes, then by subject:
  A = subject not in the fold's train set (new person + new scene), B = subject ID in the fold's train set
  (scenes 2-4 reuse scene-1 IDs, different recordings).
Output: <root>/summary_table.{md,csv}

Usage: python analysis/summarize_xrf55.py --root results/v7/xrf55/cross_user [--models ...]
"""

import argparse
import csv
import json
import os
import re

import numpy as np

from summarize_folds import fmt_ms

RUN = re.compile(r"^xrf55_(?:user_c(\d+)|repeat)_(.+)$")
SCENES = ("scene2", "scene3", "scene4")


def read_split(run, split):
    """-> (true, pred, subjects or None, n_classes) of <run>/<split>, or None if missing."""
    p = os.path.join(run, split, "predictions.csv")
    if not os.path.exists(p):
        return None
    with open(p, newline="") as fh:
        rd = csv.DictReader(fh)
        rows = list(rd)
        n_cls = sum(c.startswith("p_") for c in rd.fieldnames)
    t = np.array([int(r["true"]) for r in rows])
    y = np.array([int(r["pred"]) for r in rows])
    s = os.path.join(run, split, "samples.csv")
    subj = None
    if os.path.exists(s):
        with open(s, newline="") as fh:
            subj = np.array([int(r["subject"]) for r in csv.DictReader(fh)])
    return t, y, subj, n_cls


def macro_f1(t, p, n):
    f1 = []
    for c in range(n):
        tp, fp, fn = np.sum((p == c) & (t == c)), np.sum((p == c) & (t != c)), np.sum((p != c) & (t == c))
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1))


def find_runs(root):
    """{(model, norm): {fold: run_dir}}"""
    out = {}
    for norm in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        nd = os.path.join(root, norm)
        if not os.path.isdir(nd):
            continue
        for d in sorted(os.listdir(nd)):
            m = RUN.match(d)
            if m and os.path.exists(os.path.join(nd, d, "test", "predictions.csv")):
                out.setdefault((m.group(2), norm), {})[int(m.group(1) or 0)] = os.path.join(nd, d)
    return out


def collect(runs):
    c = {"folds": sorted(runs), "acc": [], "f1": [], "val": [], "params": None, "flops": None, "time_h": [],
         "scene": {s: [] for s in SCENES}, "scene_all": [], "A": [], "B": []}
    for f in c["folds"]:
        run = runs[f]
        t, p, _, n = read_split(run, "test")
        c["acc"].append(np.mean(p == t))
        c["f1"].append(macro_f1(t, p, n))
        m = os.path.join(run, "metrics.json")
        if os.path.exists(m):
            m = json.load(open(m))
            if m.get("best_val_acc") is not None:
                c["val"].append(m["best_val_acc"])
            c["params"] = m.get("total_params", c["params"])
            c["flops"] = m.get("flops_per_sample", c["flops"])
            if m.get("training_time") is not None:
                c["time_h"].append(m["training_time"] / 3600)
        sp = os.path.join(run, "xrf55_split.json")
        train_subj = set(json.load(open(sp))["train"]) if os.path.exists(sp) else set()
        ok_all, seen_all = [], []
        for s in SCENES:
            r = read_split(run, s)
            if r is None:
                continue
            t, p, subj, _ = r
            c["scene"][s].append(np.mean(p == t))
            ok_all.append(p == t)
            seen_all.append(np.isin(subj, list(train_subj)) if subj is not None else np.zeros(len(t), bool))
        if ok_all:
            ok, seen = np.concatenate(ok_all), np.concatenate(seen_all)
            c["scene_all"].append(ok.mean())
            if (~seen).any():
                c["A"].append(ok[~seen].mean())
            if seen.any():
                c["B"].append(ok[seen].mean())
    return c


BEST1 = {"acc": max, "macro_f1": max, "val_acc": max, "params": min, "gflops": min, "train_h": min}


def lead(v):
    """Leading number of a cell ("57.85 ± 4.30", "465,966"), None for "-"."""
    try:
        return float(v.split(" ")[0].replace(",", ""))
    except ValueError:
        return None


def md_rows(rows, keys, best):
    """Markdown rows, best value of every column in `best` (max or min) in bold."""
    top = {}
    for k, f in best.items():
        vals = [lead(r[k]) for r in rows if lead(r[k]) is not None]
        if vals:
            top[k] = f(vals)
    return ["| " + " | ".join(f"**{r[k]}**" if k in top and lead(r[k]) == top[k] else r[k] for k in keys) + " |"
            for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join("results", "v7", "xrf55", "cross_user"))
    ap.add_argument("--models", nargs="+", default=["wiformer_v6", "resnet1d", "cnn_gru", "that", "amcs"])
    args = ap.parse_args()

    runs = find_runs(args.root)
    norms = sorted({n for _, n in runs}, key=lambda n: (n != "sample", n))
    data = {(m, n): collect(runs[(m, n)]) for m in args.models for n in norms if (m, n) in runs}
    all_folds = sorted({f for c in data.values() for f in c["folds"]})

    rows1, rows2, missing = [], [], []
    for (m, n), c in data.items():
        lost = [f for f in all_folds if f not in c["folds"]]
        if lost:
            missing.append(f"{m} / {n}: missing fold(s) {lost}")
        rows1.append({
            "model": m, "norm": n, "folds": ",".join(map(str, c["folds"])),
            "acc": fmt_ms(c["acc"]), "macro_f1": fmt_ms(c["f1"]),
            "val_acc": fmt_ms(c["val"]) if c["val"] else "-",
            "params": f"{c['params']:,}" if c["params"] else "-",
            "gflops": f"{c['flops'] / 1e9:.2f}" if c["flops"] else "-",
            "train_h": f"{np.mean(c['time_h']):.2f}" if c["time_h"] else "-",
        })
        if c["scene_all"]:
            rows2.append({
                "model": m, "norm": n,
                **{s: fmt_ms(c["scene"][s]) if c["scene"][s] else "-" for s in SCENES},
                "all": fmt_ms(c["scene_all"]),
                "A": fmt_ms(c["A"]) if c["A"] else "-", "B": fmt_ms(c["B"]) if c["B"] else "-",
            })

    h1 = ["model", "norm", "folds", "acc", "macro_f1", "val_acc", "params", "gflops", "train_h"]
    n1 = ["Model", "Norm", "Folds", "Accuracy", "Macro-F1", "Best val acc", "Params", "GFLOPs / sample",
          "Train time (h)"]
    h2 = ["model", "norm", *SCENES, "all", "A", "B"]
    n2 = ["Model", "Norm", "Scene 2", "Scene 3", "Scene 4", "Scenes 2-4", "A: new subject", "B: subject ID in train"]
    lines = [f"# XRF55: {args.root}\n", "## Test set\n",
             "| " + " | ".join(n1) + " |", "|" + "---|" * len(n1)]
    lines += md_rows(rows1, h1, BEST1)
    if rows2:
        lines += ["\n## Zero-shot scenes 2-4 (no retraining)\n", "| " + " | ".join(n2) + " |", "|" + "---|" * len(n2)]
        lines += md_rows(rows2, h2, {k: max for k in (*SCENES, "all", "A", "B")})
    lines.append("\nMean ± sample std over folds. Bold: best of the column (highest accuracy, fewest params / "
                 "GFLOPs / hours).")
    if missing:
        lines.append("\n**Missing:**\n" + "\n".join(f"- {s}" for s in missing))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.root, "summary_table.md"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    with open(os.path.join(args.root, "summary_table.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=h1)
        w.writeheader()
        w.writerows(rows1)
    if rows2:
        with open(os.path.join(args.root, "summary_scenes.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=h2)
            w.writeheader()
            w.writerows(rows2)
    print(f"\nsaved {os.path.join(args.root, 'summary_table.md')}")


if __name__ == "__main__":
    main()
