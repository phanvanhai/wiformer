"""
Baselines vs WiFormer v6 on SSHAR-ESP, cross-user 5 folds, two normalisations (one table).

Sources (run folders <dataset>_user_c<fold>_<variant>, found with summarize_folds.find_runs):
  baselines : <baselines_root>/zscore  and  <baselines_root>/minmax     variants = --models
  WiFormer  : <wiformer_root>/zscore   (variant full)  and  <wiformer_root>/minmax  (variant minmax)
  AMCS-TCN  : <amcs_root> (amsc-tcn/code/results/v2), variants amcs_tcn_zscore_rx (per-sample, same formula as
              WiFormer --norm sub) and amcs_tcn (min-max of the train split); own training recipe of AMCS-TCN.
              FLOPs are not stored there: given by --amcs_gflops (2 x 0.50 G MACs).

Per (model, normalisation), mean ± std (sample std, as summarize_folds.py) over the folds found:
  accuracy on the 6 actions, accuracy on 7 classes, macro-F1 on 7 classes (from test/predictions.csv),
  best val accuracy, params, FLOPs / sample and training time (from metrics.json).
Missing folds are listed. Output: <baselines_root>/summary_table.{md,csv}

Usage:
  python summarize_baselines.py [--baselines_root results/baselines/sshar_cross_user]
                                [--wiformer_root results/v6/sshar_cross_user] [--models cnn_gru bimamba resnet1d]
"""

import argparse
import csv
import json
import os

import numpy as np

from summarize_folds import STATIC, find_runs, fmt_ms, read_preds

FOLDS = [0, 1, 2, 3, 4]
NORMS = [("zscore", "per-sample"), ("minmax", "min-max (train)")]


def macro_f1(t, p, n_classes=7):
    f1 = []
    for c in range(n_classes):
        tp = np.sum((p == c) & (t == c))
        fp = np.sum((p == c) & (t != c))
        fn = np.sum((p != c) & (t == c))
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1))


def collect(runs, dataset="sshar_esp"):
    """runs: {fold: path} -> dict of per-fold lists and the metrics.json fields."""
    out = {"folds": sorted(runs), "a6": [], "a7": [], "f1": [], "val": [], "params": None, "flops": None,
           "time_h": []}
    for f in out["folds"]:
        t, p = read_preds(runs[f])
        act = t != STATIC
        out["a6"].append(np.mean(p[act] == t[act]))
        out["a7"].append(np.mean(p == t))
        out["f1"].append(macro_f1(t, p))
        mpath = os.path.join(runs[f], "metrics.json")
        if not os.path.exists(mpath):                         # AMCS-TCN repo: <run>/test/metrics.json
            mpath = os.path.join(runs[f], "test", "metrics.json")
        if os.path.exists(mpath):
            m = json.load(open(mpath))
            if m.get("best_val_acc") is not None:
                out["val"].append(m["best_val_acc"])
            out["params"] = m.get("total_params", m.get("params", out["params"]))
            out["flops"] = m.get("flops_per_sample", m.get("flops", out["flops"]))
            t = m.get("training_time", m.get("train_time_s"))
            if t is not None:
                out["time_h"].append(t / 3600)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines_root", default=os.path.join("results", "baselines", "sshar_cross_user"))
    ap.add_argument("--wiformer_root", default=os.path.join("results", "v6", "sshar_cross_user"))
    ap.add_argument("--models", nargs="+", default=["cnn_gru", "bimamba", "resnet1d"])
    ap.add_argument("--amcs_root", default=os.path.join("..", "amsc-tcn", "code", "results", "v2"))
    ap.add_argument("--amcs_gflops", type=float, default=1.0, help="AMCS-TCN FLOPs / sample (G), not in its metrics")
    ap.add_argument("--dataset", default="sshar_esp")
    args = ap.parse_args()

    # (label, norm key) -> {fold: path}
    sources = []
    for norm, _ in NORMS:
        root = os.path.join(args.baselines_root, norm)
        runs = find_runs(root, args.dataset, args.models) if os.path.isdir(root) else {m: {} for m in args.models}
        for m in args.models:
            sources.append((m, norm, runs[m]))
    for norm, variant in (("zscore", "full"), ("minmax", "minmax")):
        root = os.path.join(args.wiformer_root, norm)
        runs = find_runs(root, args.dataset, [variant]) if os.path.isdir(root) else {variant: {}}
        sources.append(("wiformer_v6", norm, runs[variant]))
    amcs_v = {"zscore": "amcs_tcn_zscore_rx", "minmax": "amcs_tcn"}
    runs = (find_runs(args.amcs_root, args.dataset, list(amcs_v.values())) if os.path.isdir(args.amcs_root)
            else {v: {} for v in amcs_v.values()})
    for norm, variant in amcs_v.items():
        sources.append(("amcs_tcn", norm, runs[variant]))

    order = ["amcs_tcn"] + args.models + ["wiformer_v6"]
    rows, missing = [], []
    for model in order:
        for norm, norm_name in NORMS:
            runs = next(r for m, n, r in sources if m == model and n == norm)
            c = collect(runs, args.dataset)
            if model == "amcs_tcn" and c["folds"]:
                c["flops"] = args.amcs_gflops * 1e9
            lost = [f for f in FOLDS if f not in c["folds"]]
            if lost:
                missing.append(f"{model} / {norm}: missing fold(s) {lost}")
            ok = bool(c["folds"])
            rows.append({
                "model": model,
                "norm": norm_name,
                "folds": ",".join(map(str, c["folds"])) or "-",
                "acc6": fmt_ms(c["a6"]) if ok else "-",
                "acc7": fmt_ms(c["a7"]) if ok else "-",
                "macro_f1": fmt_ms(c["f1"]) if ok else "-",
                "val_acc": fmt_ms(c["val"]) if c["val"] else "-",
                "params": f"{c['params']:,}" if c["params"] else "-",
                "gflops": f"{c['flops'] / 1e9:.2f}" if c["flops"] else "-",
                "train_h": f"{np.mean(c['time_h']):.2f}" if c["time_h"] else "-",
            })

    hdr = ["model", "norm", "folds", "acc6", "acc7", "macro_f1", "val_acc", "params", "gflops", "train_h"]
    names = ["Model", "Normalisation", "Folds", "Acc 6 actions", "Acc 7 classes", "Macro-F1 (7)", "Best val acc",
             "Params", "GFLOPs / sample", "Train time (h)"]
    lines = ["# SSHAR-ESP, cross-user, 5 folds (seed 42): baselines vs WiFormer v6\n",
             "| " + " | ".join(names) + " |", "|" + "---|" * len(names)]
    lines += ["| " + " | ".join(r[k] for k in hdr) + " |" for r in rows]
    lines.append("\nMean ± sample std over folds. 6 actions: a prediction 'static' counts as wrong.")
    if missing:
        lines.append("\n**Missing:**\n" + "\n".join(f"- {s}" for s in missing))
    text = "\n".join(lines)
    print(text)

    os.makedirs(args.baselines_root, exist_ok=True)
    with open(os.path.join(args.baselines_root, "summary_table.md"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    with open(os.path.join(args.baselines_root, "summary_table.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=hdr)
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved {os.path.join(args.baselines_root, 'summary_table.md')} and .csv")


if __name__ == "__main__":
    main()
