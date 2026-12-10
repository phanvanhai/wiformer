"""
main.py

WiFi HAR Benchmark
"""

import argparse
import json
import os
import random
import sys
import time

# Flush every line even when stdout is a pipe (Kaggle / subprocess), so the
# log always appears as training goes on.
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except AttributeError:
    pass

import numpy as np

import torch

from datasets import load_dataset, xrf55_check_rx
from models import get_model
from train import train
from metrics import (
    evaluate_model,
    measure_model_complexity,
    save_model_complexity,
    save_split_reports,
)

# ============================================================
# Global seed
# ============================================================
SEED = 42

def set_seed(seed=SEED):
    """
    Set global random seed for reproducibility.

    Covers
    ------
    - Python `random`
    - NumPy
    - PyTorch (CPU + CUDA)
    - cuDNN deterministic mode
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# Argument Parser
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="WiFi HAR Benchmark"
    )

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=[
            "ut_har",
            "xrf55",
            "sshar_esp",
            "sshar_asus",
        ],
        help="Dataset name",
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=[
            "mlp",
            "cnn5",
            "bilstm",
            "vit",
            "resnet18",
            "resnet1d",
            "cnn_gru",
            "wiformer",
            "wiformer_v4",
            "wiformer_v5",
            "wiformer_v6",
            "bimamba",
            "that",
            "amcs",
        ],
        help="Model name",
    )

    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="Dataset root directory",
    )

    parser.add_argument(
        "--result_root",
        type=str,
        default="results",
        help="Directory to save results",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--accum_steps",
        type=int,
        default=1,
        help="Gradient accumulation steps (effective batch = batch_size * accum_steps)",
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Early stopping: stop after N epochs without val-acc improvement (0 = off). "
             "Default: 0 for wiformer / wiformer_v4 / wiformer_v5 / wiformer_v6 (full cosine schedule), 10 for the other models",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Default: per-model (wiformer=32, others=64)",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Default: 1e-3 for all models",
    )

    parser.add_argument(
        "--optimizer",
        type=str,
        default=None,
        choices=["adam", "adamw"],
        help="Default: adam for all models",
    )

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=None,
        help="Default: 0 for all models",
    )

    parser.add_argument(
        "--warmup_epochs",
        type=int,
        default=None,
        help="Linear warmup epochs before the scheduler (wiformer=5)",
    )

    parser.add_argument(
        "--scheduler",
        type=str,
        default="none",
        choices=[
            "none",
            "steplr",
            "multisteplr",
            "cosineannealinglr",
            "reducelronplateau",
            "onecyclelr",
        ],
        help="Optional learning rate scheduler",
    )

    parser.add_argument(
        "--scheduler-step-size",
        type=int,
        default=30,
        help="Step size for StepLR",
    )

    parser.add_argument(
        "--scheduler-milestones",
        type=str,
        default="",
        help="Comma-separated milestones for MultiStepLR",
    )

    parser.add_argument(
        "--scheduler-gamma",
        type=float,
        default=0.1,
        help="Gamma for scheduler decay",
    )

    parser.add_argument(
        "--scheduler-t-max",
        type=int,
        default=None,
        help="T_max for CosineAnnealingLR (default: epochs - warmup)",
    )

    parser.add_argument(
        "--scheduler-eta-min",
        type=float,
        default=0.0,
        help="Eta min for CosineAnnealingLR",
    )

    parser.add_argument(
        "--scheduler-patience",
        type=int,
        default=10,
        help="Patience for ReduceLROnPlateau",
    )

    parser.add_argument(
        "--scheduler-threshold",
        type=float,
        default=1e-4,
        help="Threshold for ReduceLROnPlateau",
    )

    parser.add_argument(
        "--scheduler-max-lr",
        type=float,
        default=None,
        help="Max LR for OneCycleLR",
    )

    parser.add_argument(
        "--scheduler-steps-per-epoch",
        type=int,
        default=None,
        help="Steps per epoch for OneCycleLR",
    )

    parser.add_argument(
        "--scheduler-total-steps",
        type=int,
        default=None,
        help="Total steps for OneCycleLR",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=[
            "cpu",
            "cuda",
        ],
    )

    parser.add_argument(
        "--k2_layers",
        type=int,
        default=2,
        help="WiFormer: number of layers in Block 2 (Rx x Sub attention)",
    )

    parser.add_argument(
        "--k3_layers",
        type=int,
        default=None,
        help="WiFormer: number of layers in Block 3 (temporal Transformer). Default: 6; "
             "wiformer_v6: max(2, round(K / 5)) from the number of moments K",
    )

    parser.add_argument(
        "--k1_branch",
        type=str,
        default="both",
        choices=["both", "time", "freq", "none"],
        help="WiFormer Block 1 branches: Conv1d+FFT (both), Conv1d only (time), FFT only (freq), no Block 1 = Linear(W, D) on the raw window (none)",
    )

    # ---- WiFormer ablation knobs (defaults = full model) ----
    parser.add_argument(
        "--k2_mode",
        type=str,
        default="joint",
        choices=["joint", "per_rx", "pool"],
        help="WiFormer Block 2: joint Rx x Sub attention / attention per Rx then mean / mean pooling",
    )
    parser.add_argument(
        "--k2_pe",
        type=str,
        default="sub",
        choices=["sub", "rx_sub", "none"],
        help="WiFormer Block 2 positional embedding",
    )
    parser.add_argument(
        "--k3_pos",
        type=str,
        default="alibi",
        choices=["alibi", "learned", "none"],
        help="WiFormer Block 3 positional encoding (k3_layers=0 -> mean pooling over windows)",
    )
    parser.add_argument(
        "--ant_mode",
        type=str,
        default="first",
        choices=["first", "all"],
        help="WiFormer: keep antenna[0] of each Rx, or use every (rx, antenna) as a view",
    )
    parser.add_argument(
        "--no_sample_norm",
        action="store_true",
        help="WiFormer v2: disable per-sample normalisation (v4 style: mean per (rx, sub), std per rx); the loader global z-score is used instead",
    )
    # ---- WiFormer capacity (defaults: 3 Conv1d + flat4, Block 2 2 layers, Block 3 6 layers) ----
    parser.add_argument("--d_model", type=int, default=64, help="WiFormer: token dim D (all blocks)")
    parser.add_argument("--feat", type=int, default=64, help="WiFormer Block 1: Conv1d output channels")
    parser.add_argument("--k1_conv", type=int, default=3, choices=[2, 3, 4],
                        help="WiFormer Block 1: number of Conv1d layers")
    parser.add_argument("--k1_pool", type=str, default="flat4",
                        help="WiFormer Block 1: 'avg' (global avg) or 'flatN' (keep N steps, e.g. flat4)")
    parser.add_argument("--k2_heads", type=int, default=4, help="WiFormer Block 2: attention heads")
    parser.add_argument("--k2_ff", type=int, default=None, help="WiFormer Block 2: FFN width (default 4*D)")
    parser.add_argument("--k3_heads", type=int, default=4, help="WiFormer Block 3: attention heads")
    parser.add_argument("--k3_ff", type=int, default=None, help="WiFormer Block 3: FFN width (default 4*D)")
    parser.add_argument("--dropout", type=float, default=0.1, help="WiFormer: dropout")
    parser.add_argument("--sub_group", type=int, default=1,
                        help="WiFormer: average every N adjacent subcarriers before Block 1 (56 -> 56/N tokens)")
    parser.add_argument("--window", type=int, default=None,
                        help="WiFormer window W in samples (wiformer default 64, 0 = one window over the "
                             "whole sequence; wiformer_v4 default: from --window_sec and --fs)")
    parser.add_argument("--stride", type=int, default=None,
                        help="WiFormer stride (wiformer default 32, wiformer_v4 default W // 2)")
    # ---- WiFormer v4 ----
    parser.add_argument("--v4_ablation", type=str, default="full",
                        choices=["full", "wo_fft", "wo_conv", "wo_block1", "wo_block2", "wo_block3", "freq_mean", "hybrid"],
                        help="WiFormer v4 core ablation (Block 1 views / remove one block); "
                             "freq_mean = spectral view only + mean over Rx x Sub; "
                             "hybrid = [Conv -> Block 2] fused per window with the averaged spectrum")
    parser.add_argument("--mod_drop", type=float, default=None,
                        help="Training-only probability of zeroing the Block 2 branch h_k (per sample), "
                             "so the averaged-spectrum branch is also used. "
                             "Default: 0 for wiformer_v4 (ablation hybrid only), 0.5 for wiformer_v5")
    parser.add_argument("--v5_ablation", type=str, default="full",
                        choices=["full", "wo_shape", "wo_speed", "shape_mean", "wo_order"],
                        help="WiFormer v5 ablation: wo_shape / wo_speed = one branch only; "
                             "shape_mean = Block 2 replaced by the mean over Rx x Sub; "
                             "wo_order = Block 3 replaced by the mean over the moments")
    parser.add_argument("--v6_ablation", type=str, default="full",
                        choices=["full", "wo_shape", "wo_speed", "shape_mean", "wo_order"],
                        help="WiFormer v6 ablation: wo_shape / wo_speed = one branch only; "
                             "shape_mean = Block 2 replaced by the mean over Rx x Sub; "
                             "wo_order = Block 3 replaced by the mean over the moments")
    parser.add_argument("--k3_bias", type=str, default="signed", choices=["signed", "sym"],
                        help="WiFormer v5 Block 3 relative bias: signed b[i - j] (default) or "
                             "symmetric b[|i - j|] (ablation, no before / after)")
    parser.add_argument("--k2_bias", type=str, default="rel", choices=["rel", "none"],
                        help="WiFormer v5 Block 2 positional bias: rel = |ds| within a RX + constant across "
                             "RX + CLS (default); none = no positional bias, plain attention over the set of "
                             "channels (ablation k2_nobias)")
    parser.add_argument("--k2_abs", type=str, default="none", choices=["none", "sub"],
                        help="WiFormer v5 Block 2 absolute position: none (default); sub = learned embedding "
                             "of the subcarrier index, shared by RX and moments, added to the channel tokens "
                             "(ablation abs_sub / nonorm_abs)")
    parser.add_argument("--ant_merge", action="store_true",
                        help="WiFormer v5: the view is the RX, not the antenna. Keep all antennas, merge the "
                             "tokens of the antennas of one (rx, sub) by Linear(n_ant*D, D) before Block 2 "
                             "(UT_HAR: 1 RX x 3 antennas x 30 subcarriers; ablation nonorm_ant)")
    parser.add_argument("--speed_level", action="store_true",
                        help="WiFormer v5 speed branch: add the mean amplitude of every channel in each window "
                             "(static level pattern = posture), Linear(R*S, D). For data where the level is kept "
                             "(UT_HAR nonorm); off by default")
    parser.add_argument("--spec_win", type=str, default="hann", choices=["hann", "rect"],
                        help="WiFormer v5 speed branch: window before the FFT (hann = per-window mean "
                             "removed + Hann scaled to mean 1, default; rect = no window, ablation)")
    parser.add_argument("--fusion", type=str, default="linear", choices=["linear", "gate"],
                        help="WiFormer v5: fusion of the shape / speed branches per moment "
                             "(linear = Linear(2D, D) on the concatenation; gate = scalar gate per moment)")
    parser.add_argument("--norm", type=str, default=None, choices=["sub", "none"],
                        help="WiFormer v4 / v5 only, in-model per-sample normalisation: sub = minus mean per "
                             "(rx, sub), / std per rx (default); none = keep the loader's input. WiFormer v6 has "
                             "no in-model normalisation: the loader normalises (--sshar_norm / --ut_har_norm)")
    parser.add_argument("--class_weights", type=str, default=None,
                        help="Weighted CE: comma list of K floats (e.g. AMCS-TCN UT_HAR: 1,1,0.8,1,0.8,1.5,2) "
                             "or 'auto' (inverse train frequency, mean 1). Default: none")
    parser.add_argument("--window_sec", type=float, default=0.3,
                        help="WiFormer v4: window length in seconds (W = nearest power of two to window_sec * fs)")
    parser.add_argument("--fs", type=float, default=None,
                        help="WiFormer v4: sampling rate in Hz (default per dataset: sshar_esp = 200, ut_har = 125)")
    parser.add_argument(
        "--run_name",
        type=str,
        default="",
        help="Suffix of the result folder: <dataset>_<model>[_<run_name>]",
    )
    parser.add_argument(
        "--run_dir",
        type=str,
        default="",
        help="Full name of the result folder under --result_root (overrides the "
             "<dataset>_<model>[_<run_name>] naming)",
    )
    parser.add_argument("--seed", type=int, default=SEED,
                        help=f"Global random seed (default {SEED})")
    parser.add_argument("--ut_har_norm", type=str, default="sample",
                        choices=["minmax_sample", "minmax_train", "sample"],
                        help="UT_HAR input scaling of the loader, for every model: sample = per-sample "
                             "normalisation (minus the time mean of every (ant, sub), / one std per antenna; "
                             "default); minmax_train = one global min / max of the TRAIN split applied to every "
                             "split; minmax_sample = per-sample min-max")
    parser.add_argument("--ut_har_layout", type=str, default="transpose", choices=["transpose", "reshape"],
                        help="UT_HAR input layout: transpose = (90 channels, 250 time) (default); reshape = "
                             "data.reshape(N, 90, 250) as the BiMamba code (KUSTTHY), mixes time and channels "
                             "(only to check that paper's protocol)")
    parser.add_argument("--ut_har_merge_val_test", action="store_true",
                        help="UT_HAR: X_val + X_test merged and used as both val and test, as the BiMamba code "
                             "(checkpoint selected on the test data; only to check that paper's protocol)")
    parser.add_argument("--sshar_norm", type=str, default="sample", choices=["zscore", "minmax_train", "sample"],
                        help="SSHAR input scaling of the loader, for every model: sample = per-sample "
                             "normalisation (minus the time mean of every (rx, ant, sub), / one std per (rx, ant); "
                             "default); minmax_train = one global min / max of the TRAIN split applied to every "
                             "split; zscore = one global mean / std of the TRAIN split. WiFormer v4 / v5 skip the "
                             "loader scaling unless --norm=none")

    parser.add_argument("--xrf_classes", type=str, default="body14", choices=["body14", "all55"],
                        help="XRF55 classes: body14 = the 14 Body Motion actions 31-44 (default); all55 = all 55")
    parser.add_argument("--xrf_norm", type=str, default="sample", choices=["sample", "raw"],
                        help="XRF55 input of the loader, for every model: sample = per-sample normalisation (minus "
                             "the time mean of every (rx, ant, sub), / one std per (rx, ant); default); raw = CSI "
                             "amplitude as stored (as the XRF55 code)")
    parser.add_argument("--xrf_fs", type=int, default=200, choices=[200, 100],
                        help="XRF55 sampling rate: 200 Hz as stored (T 1000, default) or 100 Hz (mean of every 2 "
                             "points, T 500)")
    parser.add_argument("--xrf_rx", type=str, default="0,1,2",
                        help="XRF55 receivers kept (X5 RX ablation), comma separated, e.g. '0' or '0,2' "
                             "(default all 3: '0,1,2'); WiFormer v6 gets n_rx = len(rx)")

    parser.add_argument(
            "--case_split",
            type=int,
            default=0,
            choices=[0, 1, 2, 3, 4],
            help="case split: 0..4 for --split_mode=user, 0..3 for --split_mode=position"
        )

    parser.add_argument(
            "--split_mode",
            type=str,
            default="repeat",
            choices=["repeat", "user", "position"],
            help="split: 'repeat' (by repetition; SSHAR dir00 1-6/7-8/9-10, "
                 "dir01/02 1-3/4/5; XRF55 scene 1 rep 1-12/13-14/15-20), 'user' (cross-user, uses --case_split; "
                 "SSHAR 6/2/2 subjects; XRF55 scene 1, 18/6/6 subjects) "
                 "or 'position' (SSHAR cross-position, --case_split 0..3 holds out pos %% 4 == case)"
        )

    return parser.parse_args()


def resolve_class_weights(spec, train_loader, num_classes):
    """--class_weights: None | 'auto' (inverse train frequency, mean 1) | 'w0,w1,...'"""
    if not spec:
        return None
    if spec == "auto":
        ys = torch.cat([y for _, y in train_loader]).long()
        counts = torch.bincount(ys, minlength=num_classes).float().clamp(min=1)
        return (counts.sum() / (num_classes * counts)).tolist()
    w = [float(v) for v in spec.split(",")]
    if len(w) != num_classes:
        raise ValueError(f"--class_weights has {len(w)} values, dataset has {num_classes} classes")
    return w


def get_default_train_cfg(model_name):
    """Per-model defaults for lr / batch size / optimizer."""
    model_name = model_name.lower()
    if model_name in ("wiformer", "wiformer_v4", "wiformer_v5", "wiformer_v6"):
        # Adam, lr=1e-3 (as in common WiFi-HAR baselines). Warmup + cosine
        # are kept for the Transformer so the large initial lr stays stable.
        # No early stopping, so the cosine schedule runs to the end
        # (the checkpoint is still the best one on val).
        return {
            "lr": 1e-3,
            "batch_size": 32,
            "optimizer": "adam",
            "weight_decay": 0.0,
            "warmup_epochs": 5,
            "patience": 0,
        }
    return {
        "lr": 1e-3,
        "batch_size": 64,
        "optimizer": "adam",
        "weight_decay": 0.0,
        "warmup_epochs": 0,
        "patience": 10,
    }


def get_default_scheduler_cfg(model_name, epochs=100, warmup_epochs=0):
    model_name = model_name.lower()
    if model_name in ("wiformer", "wiformer_v4", "wiformer_v5", "wiformer_v6"):
        return {
            "name": "cosineannealinglr",
            "args": {
                "t_max": max(1, epochs - warmup_epochs),
            },
        }
    if model_name == "resnet1d":
        return {
            "name": "multisteplr",
            "args": {
                "milestones": [40, 80, 120, 160],
                "gamma": 0.5,
            },
        }
    if model_name == "resnet18":
        return {
            "name": "steplr",
            "args": {
                "step_size": 30,
                "gamma": 0.1,
            },
        }
    return None


def save_xrf55_samples(loaders, save_dir):
    """<split>/samples.csv (same row order as predictions.csv): scene, subject, action, rep of every sample,
    and xrf55_split.json with the subjects of each split (summarize_xrf55.py: zero-shot groups by subject)."""
    subjects = {}
    for split, loader in loaders.items():
        rows = loader.dataset.samples
        subjects[split] = sorted({s["subject"] for s in rows})
        if split == "train":
            continue                                          # shuffled loader: predictions in another order
        with open(os.path.join(save_dir, split, "samples.csv"), "w", encoding="utf-8") as fh:
            fh.write("sample,scene,subject,action,rep\n")
            fh.writelines(f"{i},{s['scene']},{s['subject']},{s['action']},{s['rep']}\n" for i, s in enumerate(rows))
    with open(os.path.join(save_dir, "xrf55_split.json"), "w", encoding="utf-8") as fh:
        json.dump(subjects, fh, indent=1)


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()
    if args.model in ("wiformer_v4", "wiformer_v5"):
        args.norm = args.norm or "sub"                        # in-model per-sample normalisation by default
    elif args.norm is not None:
        raise ValueError(f"--norm is for WiFormer v4 / v5; {args.model} gets its input normalised by the loader "
                         "(--sshar_norm / --ut_har_norm)")
    if args.k3_layers is None and args.model != "wiformer_v6":
        args.k3_layers = 6                                    # v6: from K inside the model
    train_defaults = get_default_train_cfg(args.model)
    for key, value in train_defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    # --------------------------------------------------------
    # Reproducibility
    # --------------------------------------------------------
    set_seed(args.seed)
    print(f"Seed = {args.seed}")
    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("=" * 60)
    print("WiFi HAR Benchmark")
    print("=" * 60)
    print("Dataset :", args.dataset)
    print("Model   :", args.model)
    print("Device  :", device)
    print()

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------
    dataset_kwargs = {}
    dataset_kwargs["case_split"] = args.case_split
    dataset_kwargs["split_mode"] = args.split_mode
    if args.dataset == "ut_har" and args.ut_har_norm == "minmax_train":
        dataset_kwargs["norm_type"] = "minmax_train"
    if args.dataset == "ut_har" and args.ut_har_layout != "transpose":
        dataset_kwargs["ut_har_layout"] = args.ut_har_layout
    if args.dataset == "ut_har" and args.ut_har_merge_val_test:
        dataset_kwargs["ut_har_merge_val_test"] = True
    if args.dataset == "ut_har" and args.ut_har_norm == "sample":
        dataset_kwargs["norm_type"] = "sample"
    if args.dataset.startswith("sshar") and args.sshar_norm == "minmax_train":
        # global min / max of the TRAIN split of the fold, as AMCS-TCN 'minmax' (keeps the static level);
        # only meaningful when the model does not normalise every sample itself (WiFormer v4 / v5: --norm=none)
        if args.model in ("wiformer_v4", "wiformer_v5") and args.norm == "sub":
            raise ValueError("--sshar_norm=minmax_train needs --norm=none (the per-sample norm would cancel it)")
        dataset_kwargs["norm_type"] = "minmax_train"
    if args.dataset.startswith("sshar") and args.sshar_norm == "sample":
        # per-sample normalisation in the loader, for every model (WiFormer v6 included); the older WiFormer
        # versions normalise in the model
        if args.model in ("wiformer_v4", "wiformer_v5") and args.norm == "sub":
            raise ValueError(f"--sshar_norm=sample: {args.model} normalises every sample itself (--norm=sub)")
        dataset_kwargs["norm_type"] = "sample"
    if args.dataset == "xrf55":
        if args.model in ("wiformer", "wiformer_v4", "wiformer_v5"):
            raise ValueError(f"{args.model} is not set up for XRF55 (use wiformer_v6)")
        if args.split_mode == "position":
            raise ValueError("--split_mode=position is only for SSHAR")
        args.xrf_rx = ",".join(map(str, xrf55_check_rx(args.xrf_rx)))
        if args.xrf_rx != "0,1,2" and args.model in ("that", "amcs"):
            raise ValueError(f"--xrf_rx: {args.model} has a fixed 3-RX layout on XRF55 (use wiformer_v6 / resnet1d / cnn_gru)")
        dataset_kwargs.update(norm_type=args.xrf_norm, xrf_classes=args.xrf_classes, xrf_fs=args.xrf_fs,
                              xrf_rx=args.xrf_rx)
        if args.model == "wiformer_v6" and args.fs is None:
            args.fs = args.xrf_fs                             # window sizes follow the sampling rate
    if args.model == "bimamba" and args.dataset.startswith("sshar"):
        # BiMamba reads 250 time steps (UT_HAR already has T = 250): adaptive max pool in the loader, after the normalisation
        dataset_kwargs["target_time"] = 250
    if args.model in ("wiformer_v4", "wiformer_v5") and args.dataset.startswith("sshar") and args.norm == "sub" \
            and args.sshar_norm == "zscore":
        # WiFormer v4 normalises every sample itself (mean per (rx, sub), std per rx),
        # which cancels any global z-score -> skip the dataset's mean/std pass.
        dataset_kwargs["normalize"] = False
    if args.model == "wiformer" and args.dataset.startswith("sshar") and not args.no_sample_norm:
        # WiFormer v2 now uses the v4 per-sample normalisation (std per rx), which a
        # global z-score would distort -> skip the dataset's mean/std pass as in v4.
        dataset_kwargs["normalize"] = False

    if args.model == "cnn_gru":
        train_loader, val_loader, test_loader, info = load_dataset(
            name=args.dataset,
            root_dir=args.data_root,
            batch_size=args.batch_size,
            shape_option="3d",
            intel_shape=True,
            **dataset_kwargs,
        )
    else:
        train_loader, val_loader, test_loader, info = load_dataset(
            name=args.dataset,
            root_dir=args.data_root,
            batch_size=args.batch_size,
            intel_shape=True,
            **dataset_kwargs,
        )

    input_shape = info["input_shape"]
    num_classes = info["num_classes"]
    train_size = info["train_size"]
    val_size = info["val_size"]
    test_size = info["test_size"]

    print("Input Shape :", input_shape)
    print("Classes     :", num_classes)
    print("Train Size  :", train_size)
    print("Val Size    :", val_size)
    print("Test Size   :", test_size)
    print()

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------
    model_kwargs = {}
    if args.model == "wiformer":
        model_kwargs.update(
            k2_layers=args.k2_layers,
            k3_layers=args.k3_layers,
            k1_branch=args.k1_branch,
            k2_mode=args.k2_mode,
            k2_pe=args.k2_pe,
            k3_pos=args.k3_pos,
            ant_mode=args.ant_mode,
            sample_norm=not args.no_sample_norm,
            window=64 if args.window is None else args.window,
            stride=32 if args.stride is None else args.stride,
            d_model=args.d_model,
            feat=args.feat,
            k1_conv=args.k1_conv,
            k1_pool=args.k1_pool,
            k2_heads=args.k2_heads,
            k2_ff=args.k2_ff,
            k3_heads=args.k3_heads,
            k3_ff=args.k3_ff,
            dropout=args.dropout,
            sub_group=args.sub_group,
        )
    elif args.model == "wiformer_v4":
        model_kwargs.update(
            ablation=args.v4_ablation,
            norm=args.norm,
            mod_drop=args.mod_drop or 0.0,
            window_sec=args.window_sec,
            fs=args.fs,
            window=args.window,
            stride=args.stride,
            d_model=args.d_model,
            feat=args.feat,
            k1_conv=args.k1_conv,
            k1_pool=args.k1_pool,
            k2_layers=args.k2_layers,
            k2_heads=args.k2_heads,
            k2_ff=args.k2_ff,
            k3_layers=args.k3_layers,
            k3_heads=args.k3_heads,
            k3_ff=args.k3_ff,
            dropout=args.dropout,
        )
    elif args.model == "wiformer_v5":
        model_kwargs.update(
            ablation=args.v5_ablation,
            norm=args.norm,
            mod_drop=0.5 if args.mod_drop is None else args.mod_drop,
            spec_win=args.spec_win,
            fusion=args.fusion,
            k3_bias=args.k3_bias,
            speed_level=args.speed_level,
            k2_bias=args.k2_bias,
            k2_abs=args.k2_abs,
            ant_merge=args.ant_merge,
            window_sec=args.window_sec,
            fs=args.fs,
            window=args.window,
            stride=args.stride,
            d_model=args.d_model,
            feat=args.feat,
            k1_conv=args.k1_conv,
            k1_pool=args.k1_pool,
            k2_layers=args.k2_layers,
            k2_heads=args.k2_heads,
            k2_ff=args.k2_ff,
            k3_layers=args.k3_layers,
            k3_heads=args.k3_heads,
            k3_ff=args.k3_ff,
            dropout=args.dropout,
        )
    elif args.model == "wiformer_v6":
        model_kwargs.update(
            ablation=args.v6_ablation,
            mod_drop=0.5 if args.mod_drop is None else args.mod_drop,
            fusion=args.fusion,
            k3_bias=args.k3_bias,
            k2_bias=args.k2_bias,
            window_sec=args.window_sec,
            fs=args.fs,
            window=args.window,
            stride=args.stride,
            d_model=args.d_model,
            feat=args.feat,
            k1_conv=args.k1_conv,
            k1_pool=args.k1_pool,
            k2_layers=args.k2_layers,
            k2_heads=args.k2_heads,
            k2_ff=args.k2_ff,
            k3_layers=args.k3_layers,
            k3_heads=args.k3_heads,
            k3_ff=args.k3_ff,
            dropout=args.dropout,
        )
        if args.dataset == "xrf55":
            model_kwargs["n_rx"] = len(args.xrf_rx.split(","))

    model = get_model(
        model_name=args.model,
        input_shape=input_shape,
        num_classes=num_classes,
        dataset=args.dataset,
        **model_kwargs,
    )
    if args.model == "wiformer_v6":
        # sizes derived from the input (fs, T) inside the model -> keep them in config.json
        args.window, args.stride, args.k3_layers = model.window, model.stride, model.k3_layers
    model = model.to(device)

    scheduler_cfg = get_default_scheduler_cfg(
        args.model, args.epochs, args.warmup_epochs
    )
    if args.scheduler and args.scheduler.lower() != "none":
        scheduler_cfg = {
            "name": args.scheduler,
            "args": {
                "step_size": args.scheduler_step_size,
                "gamma": args.scheduler_gamma,
                "milestones": args.scheduler_milestones,
                "t_max": (
                    args.scheduler_t_max
                    if args.scheduler_t_max is not None
                    else max(1, args.epochs - args.warmup_epochs)
                ),
                "eta_min": args.scheduler_eta_min,
                "patience": args.scheduler_patience,
                "threshold": args.scheduler_threshold,
                "max_lr": args.scheduler_max_lr,
                "steps_per_epoch": args.scheduler_steps_per_epoch,
                "total_steps": args.scheduler_total_steps,
            },
        }

    if scheduler_cfg is not None:
        scheduler_cfg["warmup_epochs"] = args.warmup_epochs
    optimizer_cfg = {
        "name": args.optimizer,
        "weight_decay": args.weight_decay,
    }
    print(
        f"Optimizer : {args.optimizer} (lr={args.lr}, wd={args.weight_decay})  "
        f"Batch: {args.batch_size} x accum {args.accum_steps}  "
        f"Scheduler: {scheduler_cfg['name'] if scheduler_cfg else 'none'} "
        f"(warmup={args.warmup_epochs})"
    )

    # --------------------------------------------------------
    # Result folder
    # --------------------------------------------------------
    run_dir = f"{args.dataset}_{args.model}"
    if args.run_name:
        run_dir += f"_{args.run_name}"
    if args.run_dir:
        run_dir = args.run_dir
    save_dir = os.path.join(
        args.result_root,
        run_dir,
    )
    os.makedirs(
        save_dir,
        exist_ok=True,
    )
    with open(os.path.join(save_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=4)
    # --------------------------------------------------------
    # Count and save model complexity before training
    # --------------------------------------------------------
    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    complexity = measure_model_complexity(
        model=model,
        input_shape=input_shape,
    )

    def format_count(value):
        if value is None:
            return "N/A"
        if value >= 1_000_000_000:
            return f"{value / 1_000_000_000:.3f}G"
        if value >= 1_000_000:
            return f"{value / 1_000_000:.3f}M"
        if value >= 1_000:
            return f"{value / 1_000:.3f}K"
        return str(value)

    print("Model Complexity")
    print(f"Total Params     : {format_count(total_params)}")
    print(f"Trainable Params : {format_count(trainable_params)}")
    print(f"MACs / sample    : {format_count(complexity['macs_per_sample'])}")
    print(f"FLOPs / sample   : {format_count(complexity['flops_per_sample'])}")

    save_model_complexity(
        save_dir=save_dir,
        dataset=args.dataset,
        model=args.model,
        total_params=total_params,
        trainable_params=trainable_params,
        complexity=complexity,
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------
    start_time = time.time()
    history, y_true, y_pred, best_epoch, best_acc = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        epochs=args.epochs,
        lr=args.lr,
        device=device,
        save_dir=save_dir,
        scheduler_cfg=scheduler_cfg,
        optimizer_cfg=optimizer_cfg,
        patience=args.patience,
        accum_steps=args.accum_steps,
        class_weights=resolve_class_weights(args.class_weights, train_loader, num_classes),
    )
    training_time = time.time() - start_time
    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------
    evaluate_model(
        history=history,
        y_true=y_true,
        y_pred=y_pred,
        save_dir=save_dir,
        dataset=args.dataset,
        model=args.model,
        best_epoch=best_epoch,
        train_size=train_size,
        test_size=test_size,
        training_time=training_time,
        total_params=total_params,
        trainable_params=trainable_params,
        complexity=complexity,
        val_size=val_size,
        best_val_acc=best_acc,
        epochs_trained=len(history),
    )

    # Full report of the best checkpoint on train / val / test:
    # metrics, per-class report, confusion matrix (counts + row %), predictions
    # XRF55: also the zero-shot sets scene2 / scene3 / scene4 (no retraining), with the subject of every sample
    loaders = {"train": train_loader, "val": val_loader, "test": test_loader, **info["extra_loaders"]}
    save_split_reports(
        model=model,
        loaders=loaders,
        device=device,
        save_dir=save_dir,
        dataset=args.dataset,
        num_classes=num_classes,
    )
    if args.dataset == "xrf55":
        save_xrf55_samples(loaders, save_dir)

    # Model-specific analysis on the test set (WiFormer v4: view knock-out,
    # learned bias tables, RX-permutation check)
    if hasattr(model, "analyze"):
        model.analyze(test_loader, device, save_dir)

    print()
    print("=" * 60)
    print("Finished")
    print("Result Folder")
    print(save_dir)
    print("=" * 60)

# ============================================================
# Run
# ============================================================
if __name__ == "__main__":
    main()

# python main.py --data_root=".\data\" --dataset="ut_har" --model="mlp" --case_split=0
# python main.py --data_root=<Scene dirs, comma-separated> --dataset=xrf55 --model=wiformer_v6 --split_mode=user --case_split=0