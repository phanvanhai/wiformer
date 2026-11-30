"""
eval_transfer.py - cross-room evaluation of trained WiFormer v5 runs (no retraining).

The 5 cross-user fold models trained on one room (results/v5/sshar_esp_user_c{f}_<variant>/best_model.pth)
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

Usage
  python eval_transfer.py --root results/v5 --variant full --data_root <folder with room_01/> --tag room01
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader

import datasets as D
from metrics import CLASS_NAMES
from models.wiformer_v5 import WiFormerV5

N_FOLDS = 5
N_ACT = 6                       # classes 0..5 are actions, 6 = static
INPLACE, MOVE = (0, 1, 2, 3), (4, 5)


def build_model(cfg, input_shape, num_classes):
    """WiFormer v5 with the hyper-parameters of a run (config.json written by main.py)."""
    if cfg["model"] != "wiformer_v5":
        raise ValueError(f"only wiformer_v5 runs are supported, got {cfg['model']}")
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
    p.add_argument("--root", default="results/v5", help="folder with sshar_esp_user_c{f}_<variant>/")
    p.add_argument("--variant", default="full")
    p.add_argument("--data_root", required=True, help="folder containing only the target room (e.g. room_01/)")
    p.add_argument("--tag", default="room01", help="name of the output folders / summary")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)),
                   help="fold models to evaluate (default 0..4)")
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
        model = build_model(cfg, input_shape, len(names))
        state = torch.load(os.path.join(run, "best_model.pth"), map_location="cpu")
        # drop the counters thop registers as buffers when the MACs are measured (not weights)
        state = {k: v for k, v in state.items() if not k.endswith(("total_ops", "total_params"))}
        model.load_state_dict(state)                                   # strict: same architecture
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
    path = os.path.join(args.root, "summary", f"transfer_{args.tag}.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    print(f"\nSaved: {path} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
