"""
channel_sensitivity.py - does the set of sensitive channels (rx, subcarrier) change from moment to moment?

For every sample (same preprocessing / windows as WiFormer v5: minus mean per (rx, sub), / std per rx,
W = 64, stride 32 -> K = 30 moments), channel activity e[c, k] = std of the window of channel c at moment k
(168 channels). Then:
  1. variance decomposition of log e[c, k] = channel effect + moment effect + interaction:
     share of the interaction = how much the ranking of channels changes over time
     (static samples, no motion, give the noise floor of this share);
  2. Spearman correlation between the channel profile of one active moment and
       (a) another active moment of the same sample,
       (b) the time-averaged profile of the same sample,
       (c) an active moment of another sample of the same subject / action;
  3. overlap (Jaccard) of the 17 most active channels (top 10 %) between two active moments.
Active moments = the half of the moments with the highest mean activity (motion), per sample.

Usage
  python analysis/channel_sensitivity.py --data <folder with room_02/> --per 30 --out results/v7/sshar/cross_user/summary
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

W, S = 64, 32
ACTS = {1: "ngồi", 2: "đứng", 3: "cúi", 4: "ngã", 6: "đi", 7: "chạy", 5: "nằm im", 8: "phòng trống"}
pat = re.compile(r"act(\d+)_pos(\d+)_dir(\d+)_rep(\d+)")


def activity(x):
    """x (3, 56, T) -> e (168, K): std of each channel in each window (after per-sample normalisation)."""
    x = x - x.mean(-1, keepdims=True)
    x = x / (x.reshape(3, -1).std(-1, ddof=1)[:, None, None] + 1e-6)
    seg = np.lib.stride_tricks.sliding_window_view(x, W, axis=-1)[..., ::S, :]   # (3, 56, K, W)
    return seg.std(-1).reshape(168, -1)


def decompose(le):
    """log-activity (C, K) -> share of the total variance in channel / moment / interaction effects."""
    m = le.mean()
    ch = le.mean(1, keepdims=True) - m
    mo = le.mean(0, keepdims=True) - m
    inter = le - m - ch - mo
    tot = ((le - m) ** 2).sum()
    return (ch ** 2).sum() * le.shape[1] / tot, (mo ** 2).sum() * le.shape[0] / tot, (inter ** 2).sum() / tot


def top_set(v, n=17):
    return set(np.argsort(v)[-n:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing room_02/")
    ap.add_argument("--room", default="room_02")
    ap.add_argument("--per", type=int, default=30, help="samples per (subject, activity)")
    ap.add_argument("--out", default="results/v7/sshar/cross_user/summary")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    base = os.path.join(args.data, args.room, "esp")
    rows, profiles = [], {}
    for subj in sorted(os.listdir(os.path.join(base, "rx_00"))):
        s = int(subj.split("_")[1])
        files = sorted(f for f in os.listdir(os.path.join(base, "rx_00", subj)) if f.startswith("amp"))
        for act in ACTS:
            fa = [f for f in files if int(pat.search(f).group(1)) == act]
            for fn in rng.choice(fa, size=min(args.per, len(fa)), replace=False):
                x = np.stack([np.load(os.path.join(base, rx, subj, fn))[0] for rx in ("rx_00", "rx_01", "rx_02")])
                e = activity(x.astype(np.float64))
                le = np.log(e + 1e-6)
                k_act = np.argsort(e.mean(0))[-e.shape[1] // 2:]                    # active moments
                ch, mo, inter = decompose(le)
                ch_a, mo_a, inter_a = decompose(le[:, k_act])
                # profile correlation between active moments (all pairs) and with the time average
                prof = le[:, k_act]
                avg = le.mean(1)
                rho_mm = [spearmanr(prof[:, i], prof[:, j])[0] for i in range(len(k_act)) for j in range(i + 1, len(k_act))]
                rho_avg = [spearmanr(prof[:, i], avg)[0] for i in range(len(k_act))]
                jac = [len(top_set(prof[:, i]) & top_set(prof[:, j])) / len(top_set(prof[:, i]) | top_set(prof[:, j]))
                       for i in range(len(k_act)) for j in range(i + 1, len(k_act))]
                rows.append(dict(subject=s, act=ACTS[act], file=fn, ch=ch, mo=mo, inter=inter,
                                 inter_active=inter_a, rho_moments=np.mean(rho_mm), rho_to_avg=np.mean(rho_avg),
                                 jaccard_top10=np.mean(jac), activity=e.mean()))
                profiles.setdefault((s, act), []).append(prof[:, rng.integers(prof.shape[1])])
        print(subj, "done", flush=True)
    d = pd.DataFrame(rows)

    # (c) same subject / activity, another sample: correlation between one active moment of each
    other = []
    for (s, act), ps in profiles.items():
        for i in range(len(ps) - 1):
            other.append(dict(subject=s, act=ACTS[act], rho_other_sample=spearmanr(ps[i], ps[i + 1])[0]))
    o = pd.DataFrame(other).groupby("act").rho_other_sample.mean()

    order = ["ngồi", "đứng", "cúi", "ngã", "đi", "chạy", "nằm im", "phòng trống"]
    g = d.groupby("act")[["inter", "inter_active", "ch", "mo", "rho_moments", "rho_to_avg", "jaccard_top10"]].mean()
    g["rho_other_sample"] = o
    g = g.reindex(order)
    os.makedirs(args.out, exist_ok=True)
    d.to_csv(os.path.join(args.out, "channel_sensitivity_samples.csv"), index=False)
    g.round(3).to_csv(os.path.join(args.out, "channel_sensitivity_by_act.csv"))
    pd.set_option("display.width", 200)
    print("\nmean per activity:")
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
