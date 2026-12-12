"""
walk_run_spectrum.py - centroid of the short-time amplitude spectrum (as the v5 speed branch) for walk and
run, per subject and per room, to compare rooms (cross-room shift of the 'speed' feature).

Same computation as the speed branch: per-sample normalisation (minus mean per (rx, sub), / std per rx),
windows W = 64, stride 32, minus window mean, periodic Hann, log1p|rfft| without DC (32 bins, 3.1-100 Hz),
mean over (rx, sub, window); centroid of (spectrum - min).

Usage
  python analysis/walk_run_spectrum.py --data <sshar_amp_interp folder with room_01/ room_02/> --out results/v7/sshar/cross_user/summary
"""
import argparse
import os

import numpy as np
import pandas as pd

W, S, FS = 64, 32, 200
WIN = np.hanning(W + 1)[:-1]
WIN = WIN / WIN.mean()
FREQS = np.arange(1, W // 2 + 1) * FS / W


def centroid(x):
    """x: (3, 56, T) amplitude -> centroid (Hz) of the averaged short-time amplitude spectrum."""
    x = x - x.mean(-1, keepdims=True)
    x = x / (x.reshape(3, -1).std(-1, ddof=1)[:, None, None] + 1e-6)
    seg = np.lib.stride_tricks.sliding_window_view(x, W, axis=-1)[..., ::S, :]
    seg = (seg - seg.mean(-1, keepdims=True)) * WIN
    spec = np.log1p(np.abs(np.fft.rfft(seg, axis=-1)))[..., 1:W // 2 + 1].mean((0, 1, 2))
    p = spec - spec.min()
    return float((p * FREQS).sum() / p.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/v7/sshar/cross_user/summary")
    args = ap.parse_args()
    rows = []
    for room in ("room_02", "room_01"):
        base = os.path.join(args.data, room, "esp")
        for subj in sorted(os.listdir(os.path.join(base, "rx_00"))):
            s = int(subj.split("_")[1])
            for act, name in ((6, "walk"), (7, "run")):
                files = sorted(f for f in os.listdir(os.path.join(base, "rx_00", subj)) if f.startswith(f"amp_act{act:02d}"))
                for fn in files:
                    x = np.stack([np.load(os.path.join(base, rx, subj, fn))[0] for rx in ("rx_00", "rx_01", "rx_02")])
                    rows.append(dict(room=room, subject=s, act=name, file=fn, centroid=centroid(x.astype(np.float64))))
        print(room, "done", flush=True)
    d = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    d.to_csv(os.path.join(args.out, "walk_run_centroid_rooms.csv"), index=False)

    g = d.groupby(["room", "act"]).centroid.agg(["mean", "std"]).round(2)
    print("\nper room (all subjects):\n", g.to_string())
    t = d.groupby(["room", "subject", "act"]).centroid.mean().unstack("act").round(2)
    t["gap"] = (t.run - t.walk).round(2)
    print("\nper room and subject:\n", t.to_string())
    both = sorted(set(d[d.room == "room_01"].subject) & set(d[d.room == "room_02"].subject))
    sh = d[d.subject.isin(both)].groupby(["subject", "room", "act"]).centroid.mean().unstack(["room", "act"])
    print("\nsubjects in both rooms: room_01 - room_02 (Hz):")
    for s in both:
        print(f"  {s:02d}: walk {sh.loc[s, ('room_01', 'walk')] - sh.loc[s, ('room_02', 'walk')]:+.2f}  "
              f"run {sh.loc[s, ('room_01', 'run')] - sh.loc[s, ('room_02', 'run')]:+.2f}")
    # threshold learned in room_02 (midpoint of the walk / run means) applied to room_01
    w2, r2 = d[(d.room == "room_02") & (d.act == "walk")].centroid, d[(d.room == "room_02") & (d.act == "run")].centroid
    thr = (w2.mean() + r2.mean()) / 2
    for room in ("room_02", "room_01"):
        w = d[(d.room == room) & (d.act == "walk")].centroid
        r = d[(d.room == room) & (d.act == "run")].centroid
        print(f"\nthreshold from room_02 = {thr:.2f} Hz on {room}: walk above (-> 'run') {100 * (w > thr).mean():.1f} %, "
              f"run below (-> 'walk') {100 * (r < thr).mean():.1f} %")


if __name__ == "__main__":
    main()
