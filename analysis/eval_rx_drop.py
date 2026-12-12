"""
eval_rx_drop.py - X5 R2: receivers lost at test time, no retraining.

The 3-RX cross-user models of X1 (<root>/xrf55_user_c<f>_<model>/best_model.pth, norm 'sample') are evaluated
on the test split of their fold and on the zero-shot scenes 2-4 with only a subset of the RX:
  every 1-RX subset (0 / 1 / 2) and every 2-RX subset (01 / 02 / 12), plus '012' (all, = X1 check).
How an RX is removed:
  wiformer_v6 : 'remove' = the same weights run with n_rx = len(subset) on the kept RX only (Block 2 attends over a
                set of (rx, sub) tokens and the speed branch averages the spectra of the channels present; with
                1 RX the cross-RX bias is unused). Also 'zero' (missing RX = 0), for comparison with the baselines.
  resnet1d / cnn_gru : 'zero' = channels of the missing RX set to 0 (= their time mean after the per-sample
                normalisation); the first layer has a fixed number of input channels.
Accuracy only (the X1 runs already hold the full reports).

Outputs
  <run>/rx_drop.json             {split: {method: {subset: accuracy}}}
  <out>/rx_drop_summary.{md,csv} mean ± std over folds, per model / method / subset, test and scenes 2-4

Usage
  python analysis/eval_rx_drop.py --root results/v7/xrf55/cross_user/sample --data_root <xrf55 roots> \
      --out results/v7/xrf55/rx_ablation [--models wiformer_v6 resnet1d cnn_gru] [--folds 0 1 2 3 4]
"""

import argparse
import csv
import itertools
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (datasets, models)
import datasets as D
from models import get_model
from summarize_folds import fmt_ms

SUBSETS = ["0", "1", "2", "01", "02", "12", "012"]
SPLITS = ["test", *D.XRF55_SCENE_SPLITS]
V6_KEYS = ["window_sec", "fs", "window", "stride", "d_model", "feat", "k1_conv", "k1_pool", "k2_layers", "k2_heads",
           "k2_ff", "k3_layers", "k3_heads", "k3_ff", "dropout", "fusion", "k3_bias", "k2_bias"]
CH_PER_RX = D.XRF55_N_ANT * D.XRF55_N_SUB                              # 90 channels per RX, (RX, ant, sub) order


def methods_of(model):
    return ["remove", "zero"] if model == "wiformer_v6" else ["zero"]


def build(cfg, input_shape, num_classes, n_rx=None):
    kw = {}
    if cfg["model"] == "wiformer_v6":
        kw = {k: cfg[k] for k in V6_KEYS}
        kw.update(ablation=cfg.get("v6_ablation", "full"),
                  mod_drop=0.5 if cfg.get("mod_drop") is None else cfg["mod_drop"], n_rx=n_rx)
    return get_model(cfg["model"], input_shape, num_classes, dataset="xrf55", **kw)


def channels(subset):
    return [r * CH_PER_RX + c for r in map(int, subset) for c in range(CH_PER_RX)]


@torch.no_grad()
def accuracy(net, loader, device, keep, method, shape3d):
    """keep: channel indices of the kept RX in the (270, T) input."""
    ok = n = 0
    keep_t = torch.tensor(keep, device=device)
    for x, y in loader:
        x, y = x.to(device), y.to(device)                              # (B, 270, T)
        if method == "remove":
            x = x.index_select(1, keep_t)
        elif len(keep) < x.shape[1]:
            mask = torch.zeros(x.shape[1], device=device)
            mask[keep_t] = 1
            x = x * mask[None, :, None]
        if shape3d:
            x = x.reshape(x.shape[0], -1, D.XRF55_N_SUB, x.shape[-1])
        ok += (net(x).argmax(1) == y).sum().item()
        n += len(y)
    return ok / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join("results", "v7", "xrf55", "cross_user", "sample"))
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", default=os.path.join("results", "v7", "xrf55", "rx_ablation"))
    ap.add_argument("--models", nargs="+", default=["wiformer_v6", "resnet1d", "cnn_gru"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--subsets", nargs="+", default=SUBSETS)
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    def loader(split, fold):
        ds = D.XRF55Dataset(args.data_root, split=split, case_split=fold, split_mode="user", classes="body14",
                            norm_type="sample", shape_option="2d")
        return DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    scenes = {s: loader(s, 0) for s in D.XRF55_SCENE_SPLITS}           # same files for every fold
    res = {}                                                           # (model, method, split, subset) -> [acc per fold]
    for f in args.folds:
        loaders = {"test": loader("test", f), **scenes}
        for m in args.models:
            run = os.path.join(args.root, f"xrf55_user_c{f}_{m}")
            if not os.path.exists(os.path.join(run, "best_model.pth")):
                print(f"[skip] {run}: no best_model.pth")
                continue
            cfg = json.load(open(os.path.join(run, "config.json")))
            if cfg.get("xrf_norm", "sample") != "sample" or cfg.get("xrf_fs", 200) != 200 \
                    or cfg.get("xrf_classes", "body14") != "body14":
                raise ValueError(f"{run}: expected xrf_norm=sample, xrf_fs=200, xrf_classes=body14")
            state = torch.load(os.path.join(run, "best_model.pth"), map_location=device)
            T = loaders["test"].dataset.cache.shape[-1]
            shape3d = m == "cnn_gru"
            full_shape = (3 * D.XRF55_N_ANT, D.XRF55_N_SUB, T) if shape3d else (3 * CH_PER_RX, T)
            full = build(cfg, full_shape, 14).to(device).eval()
            full.load_state_dict(state)
            out = {}
            for meth in methods_of(m):
                for sub in args.subsets:
                    if meth == "remove":
                        net = build(cfg, (len(sub) * CH_PER_RX, T), 14, n_rx=len(sub)).to(device).eval()
                        own = net.state_dict()
                        missing, unexpected = net.load_state_dict(
                            {k: v for k, v in state.items() if k in own}, strict=False)
                        assert not missing, f"{run}: missing weights for n_rx={len(sub)}: {missing}"
                    else:
                        net = full
                    for split, ld in loaders.items():
                        a = accuracy(net, ld, device, channels(sub), meth, shape3d)
                        out.setdefault(split, {}).setdefault(meth, {})[sub] = a
                        res.setdefault((m, meth, split, sub), []).append(a)
                    print(f"fold {f} {m:12s} {meth:6s} RX {sub:3s}: test {out['test'][meth][sub] * 100:6.2f} | "
                          + " ".join(f"{s} {out[s][meth][sub] * 100:6.2f}" for s in D.XRF55_SCENE_SPLITS),
                          flush=True)
            json.dump(out, open(os.path.join(run, "rx_drop.json"), "w"), indent=2)
            mp = os.path.join(run, "metrics.json")
            ref = json.load(open(mp)).get("accuracy") if os.path.exists(mp) else None
            if ref is not None and "012" in args.subsets:
                print(f"  check: RX 012 test {out['test'][methods_of(m)[0]]['012'] * 100:.2f} "
                      f"vs X1 {ref * 100:.2f}", flush=True)
        del loaders["test"]

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for m, meth in itertools.chain.from_iterable([(m, x) for x in methods_of(m)] for m in args.models):
        for sub in args.subsets:
            if (m, meth, "test", sub) not in res:
                continue
            r = {"model": m, "method": meth, "rx": sub, "folds": len(res[(m, meth, "test", sub)])}
            for split in SPLITS:
                r[split] = fmt_ms(res[(m, meth, split, sub)])
            sc = np.mean([res[(m, meth, s, sub)] for s in D.XRF55_SCENE_SPLITS], axis=0)
            r["scenes"] = fmt_ms(list(sc))
            rows.append(r)
    keys = ["model", "method", "rx", "folds", *SPLITS, "scenes"]
    lines = ["# X5 R2: RX lost at test time (3-RX X1 models, no retraining)\n",
             "| Model | Method | RX kept | Folds | Test | Scene 2 | Scene 3 | Scene 4 | Scenes 2-4 (mean of scenes) |",
             "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    lines.append("\nAccuracy (%), mean ± sample std over folds. remove = WiFormer run with n_rx = len(RX kept); "
                 "zero = missing RX set to 0.")
    text = "\n".join(lines)
    print(text)
    open(os.path.join(args.out, "rx_drop_summary.md"), "w", encoding="utf-8").write(text + "\n")
    with open(os.path.join(args.out, "rx_drop_summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\n{(time.time() - t0) / 60:.1f} min | saved {os.path.join(args.out, 'rx_drop_summary.md')}")


if __name__ == "__main__":
    main()
