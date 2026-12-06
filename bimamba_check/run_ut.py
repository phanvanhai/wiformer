"""
UT-HAR run of the original BiMamba code (KUSTTHY, orig/), to check the ~99 % of the paper.

Same as `python orig/run.py --dataset UT`, using the original files unchanged (orig/dataset.py, orig/train_and_test.py,
orig/bidirectional_mamba.py):
  data      : UT_HAR_dataset(root): every file reshaped (N, 250, 90) -> (N, 90, 250) and min-max scaled by its OWN
              min / max (X_train, X_val, X_test separately)
  split     : train = X_train; "val" = test = X_val + X_test (996)
  loaders   : train batch 128, shuffle, drop_last=True; test batch 128
  model     : FusionModel(depth 8, embed_dim 90, channels 250, classes 7, in/out 90, kernel 5), Vim bimamba "v1"
  training  : CrossEntropyLoss, Adam lr 1e-3, 100 epochs, no scheduler, no checkpoint; every epoch prints the
              accuracy on val+test; then test() and val() of the LAST epoch model
Only changes, none of them numerical:
  - Vim "v1" Mamba from vim_mamba.py (the Vim fork of mamba_ssm is not installable on Kaggle)
  - run.py bug: FusionModel uses an undefined global `groups` and run.py passes `Group = Group` (NameError):
    groups = 3, the UT value of run.py
  - data root from the command line, DataLoader num_workers (32 in run.py), optional seed (run.py sets none),
    tqdm bars off (TQDM_DISABLE), log copied to <out>/log.txt
Outputs (in --out): log.txt, history.csv (per epoch, as printed by the original code), summary.json
  acc_last_epoch / acc_max (+ epoch): original metric = mean of the per-batch accuracies on val+test
  acc_exact_last: accuracy over the 996 samples of the last epoch model (sample-level)
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "orig"))

import numpy as np
import torch
import torch.nn as nn


class Tee:
    def __init__(self, path):
        self.f, self.out = open(path, "w", encoding="utf-8"), sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.out.flush()


def self_check(device):
    """vim_mamba v1 with the CUDA scan == the same formula with the pure-PyTorch reference scan."""
    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref
    import vim_mamba
    torch.manual_seed(0)
    m = vim_mamba.MambaV1(90, bimamba_type="v1", layer_idx=0).to(device)
    h = torch.randn(4, 252, 90, device=device)
    with torch.no_grad():
        out = m(h)
        xz = (m.in_proj.weight @ h.reshape(-1, 90).t()).reshape(-1, 4, 252).permute(1, 0, 2)
        ref = vim_mamba.bimamba_v1(xz, m.conv1d.weight, m.conv1d.bias, m.x_proj.weight, m.dt_proj.weight,
                                   m.out_proj.weight, m.out_proj.bias, -torch.exp(m.A_log.float()),
                                   -torch.exp(m.A_b_log.float()), m.D.float(), m.dt_proj.bias.float(),
                                   scan=selective_scan_ref)
    d = (out - ref).abs().max().item()
    print(f"self-check v1 (CUDA scan vs reference scan): max |diff| = {d:.2e}", flush=True)
    assert d < 1e-3, "v1 mixer does not match the reference"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="directory containing UT_HAR/data and UT_HAR/label")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=None, help="run.py sets no seed")
    p.add_argument("--workers", type=int, default=2, help="DataLoader num_workers (run.py: 32)")
    p.add_argument("--epochs", type=int, default=100, help="run.py: 100 (change only to smoke-test)")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.stdout = Tee(os.path.join(args.out, "log.txt"))
    print("args:", vars(args), flush=True)

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        self_check(device)

    import vim_mamba
    vim_mamba.patch()                                   # before importing the original model file
    import bidirectional_mamba as bm
    from dataset import UT_HAR_dataset
    from train_and_test import train, test, val
    bm.groups = 3                                       # run.py bug (undefined `groups`), UT value of run.py

    # ---- run.py, dataset == 'UT' ----
    data = UT_HAR_dataset(args.root)
    for k in sorted(data):
        print(f"  {k}: {tuple(data[k].shape)}  min {data[k].min().item():.4f}  max {data[k].max().item():.4f}")
    train_set = torch.utils.data.TensorDataset(data['X_train'], data['y_train'])
    test_set = torch.utils.data.TensorDataset(torch.cat((data['X_val'], data['X_test']), 0),
                                              torch.cat((data['y_val'], data['y_test']), 0))
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=128, shuffle=True, drop_last=True,
                                               num_workers=args.workers)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=128, shuffle=False, num_workers=args.workers)
    fusion_model = bm.FusionModel(depth=8, embed_dim=90, channels=250, num_classes=7, in_channels=90,
                                  out_channels=90, kernel_size=5).to(device)
    n_params = sum(p.numel() for p in fusion_model.parameters())
    print(f"train {len(train_set)} | val+test {len(test_set)} | params {n_params:,}", flush=True)
    criterion = nn.CrossEntropyLoss()
    t0 = time.time()
    train(model=fusion_model, tensor_loader=train_loader, val_loader=test_loader, num_epochs=args.epochs,
          learning_rate=1e-3, criterion=criterion, device=device)
    train_time = time.time() - t0
    test(model=fusion_model, tensor_loader=test_loader, criterion=criterion, device=device)
    val(model=fusion_model, tensor_loader=test_loader, criterion=criterion, device=device)
    # ---- end of run.py ----

    fusion_model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in test_loader:
            correct += (fusion_model(x.to(device)).argmax(1).cpu() == y.long()).sum().item()
    acc_exact = correct / len(test_set)

    sys.stdout.flush()
    log = open(os.path.join(args.out, "log.txt"), encoding="utf-8").read()
    num = r"([-\d.eE+]+)"
    pat = (rf"轮次：(\d+), 训练准确率：{num}, 训练损失：{num}, 训练F1分数：{num}, "
           rf"验证准确率：{num}, 验证损失：{num}, 验证F1分数：{num}")
    rows = [dict(zip(["epoch", "train_acc", "train_loss", "train_f1w", "valtest_acc", "valtest_loss",
                      "valtest_f1w"], (int(m[0]), *map(float, m[1:])))) for m in re.findall(pat, log)]
    with open(os.path.join(args.out, "history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    best = max(rows, key=lambda r: r["valtest_acc"])
    summary = dict(seed=args.seed, epochs=len(rows), params=n_params, train_time_s=round(train_time, 1),
                   acc_last_epoch=rows[-1]["valtest_acc"], f1w_last_epoch=rows[-1]["valtest_f1w"],
                   acc_max=best["valtest_acc"], acc_max_epoch=best["epoch"], acc_exact_last=acc_exact)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
