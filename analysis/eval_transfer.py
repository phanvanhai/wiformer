"""
eval_transfer.py - cross-room evaluation of trained WiFormer v5 runs (no retraining).

The 5 cross-user fold models trained on one room (results/v7/sshar/cross_user/zscore/sshar_esp_user_c{f}_<variant>/best_model.pth)
are evaluated on every sample of another room (e.g. room_01). Subjects are grouped per fold:
  A : subjects that do not exist in the training room (new room + new person)   -> main result
  B : subjects of the test or val pair of that fold (new room, person never trained on)
  C : subjects of the train part of that fold (new room only, person seen in training)

--data_root must contain only the target room (e.g. a folder holding room_01/), as for training.

Outputs
  <run>/transfer_<tag>/predictions.csv   sample, true, pred, subject, file, group, p_<class>
  <run>/transfer_<tag>/metrics.json      per group: n, 6-action accuracy, 7-class accuracy, macro-F1
  <root>/summary/transfer_<tag>.md       per-fold and mean +- std per group, class recall,
                                         error types, per-subject accuracy

Baselines (cnn_gru, resnet1d, bimamba; runs of main.py with --sshar_norm sample | minmax_train): the raw input
gets the run's loader normalisation inside BaselineWrapper; minmax_train uses the min / max of the TRAIN split
of the fold in the training room (--stats_root = folder with only room_02/), as during training.

Usage
  python analysis/eval_transfer.py --root results/v7/sshar/cross_user/zscore --variant full --data_root <folder with room_01/> --tag room01
  python analysis/eval_transfer.py --root results/v7/sshar/cross_user/baselines/minmax --variant resnet1d       --data_root <folder with room_01/> --stats_root <folder with room_02/> --tag room01
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (datasets, models)
import datasets as D
from metrics import CLASS_NAMES
from models.wiformer_v5 import WiFormerV5

N_FOLDS = 5
N_ACT = 6                       # classes 0..5 are actions, 6 = static
INPLACE, MOVE = (0, 1, 2, 3), (4, 5)


def load_amcs_class(code_dir):
    """Import AMCS_TCN_FC from the amsc-tcn repo (its package is also called `models`)."""
    import importlib
    import sys
    import types
    mine = {k: v for k, v in sys.modules.items() if k == "models" or k.startswith("models.")}
    for k in mine:
        del sys.modules[k]
    # amsc-tcn/models has no __init__.py: a temporary `models` package pointing at it
    pkg = types.ModuleType("models")
    pkg.__path__ = [os.path.join(code_dir, "models")]
    sys.modules["models"] = pkg
    try:
        cls = importlib.import_module("models.amcs_tcn_fc").AMCS_TCN_FC
    finally:
        for k in [k for k in sys.modules if k == "models" or k.startswith("models.")]:
            del sys.modules[k]
        sys.modules.update(mine)
    return cls


class AMCSWrapper(torch.nn.Module):
    """AMCS-TCN on the raw WiFormer input (B, R*S, T): reshape to (B, R, T, S) and apply the run's
    normalisation exactly as amsc-tcn/datasets/csi_dataset.py (per sample, no dataset statistics)."""

    def __init__(self, model, n_rx, n_sub, normalize):
        super().__init__()
        if normalize not in ("zscore_rx", "zscore_sample"):
            raise ValueError(f"AMCS normalize={normalize!r} needs train statistics; only zscore_rx / zscore_sample")
        self.model, self.n_rx, self.n_sub, self.normalize = model, n_rx, n_sub, normalize

    def forward(self, x):
        B, T = x.shape[0], x.shape[-1]
        x = x.reshape(B, self.n_rx, self.n_sub, T).permute(0, 1, 3, 2).double()   # (B, R, T, S)
        x = x - x.mean(dim=2, keepdim=True)
        if self.normalize == "zscore_rx":                                          # one std per (sample, RX)
            x = x / (x.flatten(2).std(dim=-1).view(B, self.n_rx, 1, 1) + 1e-6)
        else:                                                                      # one std per (sample, RX, sub)
            x = x / (x.std(dim=2, keepdim=True) + 1e-6)
        return self.model(x.float())


BASELINES = ("cnn_gru", "resnet1d", "bimamba", "vit", "that", "amcs")   # amcs = AMCS-TCN of main.py (common recipe)


class BaselineWrapper(torch.nn.Module):
    """Baseline of main.py on the raw input (B, R*S, T) of SSHAR-ESP (R = 3, A = 1, S = 56): the loader steps of
    datasets.SSHAR_ESP_Dataset in the same order: normalisation on (R, A, S, T) (sample: = WiFormer v6
    --norm sub; minmax_train: train min / max of the fold), reshape (3d for cnn_gru), time max pool (bimamba)."""

    def __init__(self, model, name, norm, data_min=None, data_max=None, target_time=None):
        super().__init__()
        if norm not in ("sample", "minmax_train"):
            raise ValueError(f"baseline sshar_norm={norm!r} not supported (sample | minmax_train)")
        if norm == "minmax_train" and (data_min is None or data_max is None):
            raise ValueError("minmax_train needs the train min / max of the fold (--stats_root)")
        self.model, self.name, self.norm = model, name, norm
        self.data_min, self.data_max, self.target_time = data_min, data_max, target_time

    def forward(self, x):
        B, T = x.shape[0], x.shape[-1]
        x = x.reshape(B, 3, 1, 56, T)
        if self.norm == "sample":
            x = x - x.mean(dim=-1, keepdim=True)
            x = x / (x.flatten(3).std(dim=-1).view(B, 3, 1, 1, 1) + 1e-6)
        else:
            x = (x - self.data_min) / (self.data_max - self.data_min)
        x = x.reshape(B, 3, 56, T) if self.name == "cnn_gru" else x.reshape(B, 168, T)
        if self.target_time is not None and T != self.target_time:
            x = torch.nn.functional.adaptive_max_pool1d(x, self.target_time)
        return self.model(x)


def build_baseline(cfg, num_classes, data_min=None, data_max=None):
    from models import get_model
    name = cfg["model"]
    target_time = 250 if name == "bimamba" else None
    shape = (3, 56, 1000) if name == "cnn_gru" else (168, target_time or 1000)
    net = get_model(name, shape, num_classes, dataset=cfg["dataset"])
    return BaselineWrapper(net, name, cfg["sshar_norm"], data_min, data_max, target_time)


def build_model(cfg, input_shape, num_classes, amcs_code=None):
    """WiFormer v5 (config.json of main.py) or AMCS-TCN FC (config.json of amsc-tcn run_all.py)."""
    if cfg.get("model") != "wiformer_v5":
        if "antennas" in cfg and "normalize" in cfg:                               # AMCS-TCN run
            if not amcs_code:
                raise ValueError("AMCS-TCN run: pass --amcs_code <amsc-tcn/code>")
            net = load_amcs_class(amcs_code)(num_classes=cfg["num_classes"], antennas=cfg["antennas"],
                                             subcarriers=cfg["subcarriers"], time_steps=cfg["time_steps"])
            return AMCSWrapper(net, cfg["antennas"], cfg["subcarriers"], cfg["normalize"])
        raise ValueError(f"unsupported run config (model={cfg.get('model')})")
    return WiFormerV5(
        input_shape, num_classes, dataset=cfg["dataset"],
        ablation=cfg.get("v5_ablation", "full"), norm=cfg.get("norm", "sub"),
        mod_drop=0.5 if cfg.get("mod_drop") is None else cfg["mod_drop"],
        spec_win=cfg.get("spec_win", "hann"), fusion=cfg.get("fusion", "linear"),
        k3_bias=cfg.get("k3_bias", "signed"),
        window_sec=cfg.get("window_sec", 0.3), fs=cfg.get("fs"), window=cfg.get("window"),
        stride=cfg.get("stride"), d_model=cfg["d_model"], feat=cfg["feat"], k1_conv=cfg["k1_conv"],
        k1_pool=cfg["k1_pool"], k2_layers=cfg["k2_layers"], k2_heads=cfg["k2_heads"], k2_ff=cfg["k2_ff"],
        k3_layers=cfg["k3_layers"], k3_heads=cfg["k3_heads"], k3_ff=cfg["k3_ff"], dropout=cfg["dropout"],
    )


def load_room(data_root, batch_size):
    """Every sample of the target room with its meta, ordered by subject then file name.
    With split_mode='user', subjects outside the val / test pairs fall into 'train', so
    train + val + test of one fold = all subjects of the room. The datasets are built directly
    (same arguments as load_dataset in main.py for WiFormer v5: no global z-score, intel_shape),
    because load_dataset refuses an empty val / test split (the target room may not have them)."""
    common = dict(root_dir=data_root, case_split=0, split_mode="user", shape_option="2d", target_time=None,
                  intel_shape=True, allowed_labels=D.DEFAULT_SELECTED_LABELS, normalize=False)
    parts = [d for d in (D.SSHAR_ESP_Dataset(split=s, **common) for s in ("train", "val", "test")) if len(d)]
    if not parts:
        raise FileNotFoundError(f"no SSHAR-ESP sample under {data_root} (expected <data_root>/room_XX/esp/rx_00/...)")
    meta = pd.DataFrame([{"subject": int(s["subject"].split("_")[1]), "file": s["files"][0].name,
                          "true": int(s["label"])} for ds in parts for s in ds.samples])
    order = np.lexsort((meta.file.values, meta.subject.values))
    return ConcatDataset(parts), meta.iloc[order].reset_index(drop=True), order


def group_of(subject, fold):
    """A: not in the training room; B: test / val pair of the fold; C: training part of the fold."""
    train, _, _ = D.sshar_user_folds(fold)
    if subject not in D.SSHAR_ALL_SUBJECTS:
        return "A"
    return "C" if subject in train else "B"


@torch.no_grad()
def predict(model, dataset, device, batch_size):
    model.eval()
    probs = []
    for x, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        probs.append(torch.softmax(model(x.to(device)).float(), dim=1).cpu())
    return torch.cat(probs).numpy()


def scores(d):
    a = d[d.true < N_ACT]
    f1 = []
    for c in range(7):
        tp = ((d.true == c) & (d.pred == c)).sum()
        fp = ((d.true != c) & (d.pred == c)).sum()
        fn = ((d.true == c) & (d.pred != c)).sum()
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return {"n": int(len(d)), "acc6": float(100 * (a.true == a.pred).mean()),
            "acc7": float(100 * (d.true == d.pred).mean()), "f1_7": float(100 * np.mean(f1))}


def error_types(d):
    e = d[(d.true < N_ACT) & (d.true != d.pred)]
    inp = int((e.true.isin(INPLACE) & e.pred.isin(INPLACE)).sum())
    mv = int((e.true.isin(MOVE) & e.pred.isin(MOVE)).sum())
    to_static = int((e.pred == 6).sum())
    return {"in-place": inp, "walk<->run": mv, "action->static": to_static,
            "other cross-group": int(len(e)) - inp - mv - to_static,
            "static->action": int(((d.true == 6) & (d.pred != 6)).sum())}


def main():
    p = argparse.ArgumentParser(description="Cross-room evaluation of WiFormer v5 fold models")
    p.add_argument("--root", default="results/v7/sshar/cross_user/zscore", help="folder with sshar_esp_user_c{f}_<variant>/")
    p.add_argument("--variant", default="full")
    p.add_argument("--data_root", required=True, help="folder containing only the target room (e.g. room_01/)")
    p.add_argument("--tag", default="room01", help="name of the output folders / summary")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)),
                   help="fold models to evaluate (default 0..4)")
    p.add_argument("--amcs_code", default=None,
                   help="amsc-tcn/code folder, to evaluate AMCS-TCN runs (e.g. --root <amsc-tcn>/results/v2 "
                        "--variant amcs_tcn_zscore_rx)")
    p.add_argument("--stats_root", default=None,
                   help="baselines with --sshar_norm minmax_train: folder with only the training room (room_02/), "
                        "for the train min / max of each fold")
    p.add_argument("--force", action="store_true",
                   help="re-evaluate folds whose transfer_<tag>/predictions.csv already exists")
    args = p.parse_args()

    names = CLASS_NAMES["sshar_esp"]
    t0 = time.time()

    def pred_path(f):
        return os.path.join(args.root, f"sshar_esp_user_c{f}_{args.variant}", f"transfer_{args.tag}",
                            "predictions.csv")

    # every fold is saved as soon as it is done -> an interrupted run resumes with the missing folds
    todo = [f for f in args.folds if args.force or not os.path.isfile(pred_path(f))]
    skipped = [f for f in args.folds if f not in todo]
    if skipped:
        print(f"[transfer] folds already done (kept): {skipped}")
    if todo:
        dataset, meta, order = load_room(args.data_root, args.batch_size)
        x0, _ = dataset[0]
        input_shape = tuple(x0.shape)
        print(f"[transfer] {len(meta)} samples, subjects {sorted(int(s) for s in meta.subject.unique())}, "
              f"input {input_shape}, device {args.device} ({time.time() - t0:.0f} s to load), folds to run {todo}")

    for f in todo:
        run = os.path.join(args.root, f"sshar_esp_user_c{f}_{args.variant}")
        with open(os.path.join(run, "config.json"), encoding="utf-8") as fh:
            cfg = json.load(fh)
        if cfg.get("model") in BASELINES:
            lo = hi = None
            if cfg.get("sshar_norm") == "minmax_train":
                if not args.stats_root:
                    raise ValueError("minmax_train baseline: pass --stats_root <folder with room_02/>")
                lo, hi = D.compute_sshar_min_max(D.SSHAR_ESP_Dataset(
                    root_dir=args.stats_root, split="train", case_split=f, split_mode="user", shape_option="2d",
                    target_time=None, intel_shape=True, allowed_labels=D.DEFAULT_SELECTED_LABELS, normalize=False))
            model = build_baseline(cfg, len(names), lo, hi)
        else:
            model = build_model(cfg, input_shape, len(names), args.amcs_code)
        ckpt = os.path.join(run, "best_model.pth")
        if not os.path.isfile(ckpt):
            ckpt = os.path.join(run, "best.pth")                       # amsc-tcn checkpoint name
        state = torch.load(ckpt, map_location="cpu")
        # drop the counters thop registers as buffers when the MACs are measured (not weights)
        state = {k: v for k, v in state.items() if not k.endswith(("total_ops", "total_params"))}
        target = model.model if isinstance(model, (AMCSWrapper, BaselineWrapper)) else model
        target.load_state_dict(state)                                  # strict: same architecture
        model.to(args.device)
        t1 = time.time()
        prob = predict(model, dataset, args.device, args.batch_size)[order]
        d = meta.copy()
        d["pred"] = prob.argmax(1)
        d["group"] = [group_of(s, f) for s in d.subject]
        for c, n in enumerate(names):
            d[f"p_{n}"] = np.round(prob[:, c], 5)
        d.insert(0, "sample", np.arange(len(d)))
        out = os.path.join(run, f"transfer_{args.tag}")
        os.makedirs(out, exist_ok=True)
        d.to_csv(os.path.join(out, "predictions.csv"), index=False)
        m = {g: scores(d[d.group == g]) for g in ("A", "B", "C") if (d.group == g).any()}
        m["all"] = scores(d)
        with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as fh:
            json.dump({"variant": args.variant, "fold": f, "data_root": args.data_root, "groups": m,
                       "group_subjects": {g: sorted(d[d.group == g].subject.unique().tolist())
                                          for g in ("A", "B", "C")}}, fh, indent=2)
        print(f"fold {f}: " + " | ".join(f"{g} acc6 {m[g]['acc6']:.2f} (n={m[g]['n']})" for g in ("A", "B", "C") if g in m)
              + f" | {time.time() - t1:.0f} s | saved {out}", flush=True)

    # ---------------- collect every fold saved so far ----------------
    all_rows, per_fold = [], []
    for f in range(N_FOLDS):
        if not os.path.isfile(pred_path(f)):
            continue
        run = os.path.join(args.root, f"sshar_esp_user_c{f}_{args.variant}")
        d = pd.read_csv(pred_path(f))
        m = {g: scores(d[d.group == g]) for g in ("A", "B", "C") if (d.group == g).any()}
        same = pd.read_csv(os.path.join(run, "test", "predictions.csv"))
        same_acc6 = float(100 * ((same.true == same.pred) & (same.true < N_ACT)).sum() / (same.true < N_ACT).sum())
        per_fold.append({"fold": f, "same_room_acc6": same_acc6, **{f"{g}_{k}": v for g in m for k, v in m[g].items()}})
        all_rows.append(d.assign(fold=f))
    if not per_fold:
        print("[transfer] no fold evaluated yet")
        return
    done_folds = [r["fold"] for r in per_fold]
    room_subjects = sorted(int(s) for s in pd.concat(all_rows).subject.unique())

    pf = pd.DataFrame(per_fold)
    allp = pd.concat(all_rows, ignore_index=True)

    # ---------------- summary (markdown) ----------------
    L = [f"# Cross-room evaluation: {args.variant}, train room_02 -> {args.tag}", "",
         f"Models: cross-user fold models {done_folds} of `{args.root}` (`best_model.pth`, no retraining). "
         f"Data: `{args.data_root}`, {len(allp) // len(done_folds)} samples, subjects {room_subjects}.", "",
         "Groups per fold: **A** = subject not in the training room (new room + new person), "
         "**B** = subject of the test / val pair of the fold (new room, person never trained on), "
         "**C** = subject in the training part of the fold (new room only).", "",
         "## Accuracy per fold (6 actions / 7 classes / macro-F1 7 classes)", "",
         "| Fold | A | B | C | same room (test, 6 actions) |", "|---|---|---|---|---|"]
    for _, r in pf.iterrows():
        cell = lambda g: (f"{r[f'{g}_acc6']:.2f} / {r[f'{g}_acc7']:.2f} / {r[f'{g}_f1_7']:.2f}"
                          if f"{g}_acc6" in r and not pd.isna(r[f"{g}_acc6"]) else "-")
        L.append(f"| {int(r['fold'])} | {cell('A')} | {cell('B')} | {cell('C')} | {r['same_room_acc6']:.2f} |")
    L.append("")
    L += [f"## Mean +- std over the fold models {done_folds}", "", "| Group | n / fold | 6 actions | 7 classes | macro-F1 |",
          "|---|---|---|---|---|"]
    for g in ("A", "B", "C"):
        if f"{g}_acc6" not in pf:
            continue
        L.append(f"| {g} | {int(pf[f'{g}_n'].mean())} | {pf[f'{g}_acc6'].mean():.2f} +- {pf[f'{g}_acc6'].std(ddof=1):.2f} | "
                 f"{pf[f'{g}_acc7'].mean():.2f} +- {pf[f'{g}_acc7'].std(ddof=1):.2f} | "
                 f"{pf[f'{g}_f1_7'].mean():.2f} +- {pf[f'{g}_f1_7'].std(ddof=1):.2f} |")
    L.append(f"| same room (test) | 1280 | {pf.same_room_acc6.mean():.2f} +- {pf.same_room_acc6.std(ddof=1):.2f} | | |")
    L.append("")

    L += [f"## Recall per class (%), pooled over the fold models {done_folds}", "",
          "| Group | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for g in ("A", "B", "C"):
        d = allp[allp.group == g]
        if d.empty:
            continue
        L.append(f"| {g} | " + " | ".join(f"{100 * (d[d.true == c].pred == c).mean():.1f}" for c in range(len(names))) + " |")
    L.append("")

    L += [f"## Error types, pooled over the fold models {done_folds} (action samples)", "",
          "| Group | action samples | in-place | walk<->run | action->static | other cross-group | static->action |",
          "|---|---|---|---|---|---|---|"]
    for g in ("A", "B", "C"):
        d = allp[allp.group == g]
        if d.empty:
            continue
        e = error_types(d)
        L.append(f"| {g} | {int((d.true < N_ACT).sum())} | {e['in-place']} | {e['walk<->run']} | {e['action->static']} | "
                 f"{e['other cross-group']} | {e['static->action']} |")
    L.append("")

    L += [f"## Confusion matrix, group A pooled over the fold models {done_folds} (rows = true)", "",
          "| true \\ pred | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    dA = allp[allp.group == "A"]
    cm = np.zeros((len(names), len(names)), int)
    np.add.at(cm, (dA.true.values, dA.pred.values), 1)
    for i, n in enumerate(names):
        L.append(f"| {n} | " + " | ".join(str(v) for v in cm[i]) + " |")
    L.append("")

    L += ["## 6-action accuracy per subject and fold model (group in brackets)", "",
          "| Subject | " + " | ".join(f"fold {f}" for f in done_folds) + " | mean |", "|---|" + "---|" * (len(done_folds) + 1)]
    for s in room_subjects:
        cells, vals = [], []
        for f in done_folds:
            d = allp[(allp.fold == f) & (allp.subject == s) & (allp.true < N_ACT)]
            acc = 100 * (d.true == d.pred).mean()
            vals.append(acc)
            cells.append(f"{acc:.1f} ({d.group.iloc[0]})")
        L.append(f"| {s:02d} | " + " | ".join(cells) + f" | {np.mean(vals):.1f} |")
    L.append("")

    os.makedirs(os.path.join(args.root, "summary"), exist_ok=True)
    path = os.path.join(args.root, "summary", f"transfer_{args.tag}.md" if args.variant == "full"
                        else f"transfer_{args.tag}_{args.variant}.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    print(f"\nSaved: {path} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
