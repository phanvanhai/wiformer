"""
plot_v5_figures.py - figures for the WiFormer v5 slides (SSHAR-ESP, cross-user 5 folds).

1. fig_error_heatmap.png : action errors per class pair (rows: variants, pooled over 5 folds).
   Cell colour = errors relative to full (x1 = same as full, darker = more errors), text = count.
2. fig_confusion_full.png: confusion matrix of full (5 folds), groups in-place | move | static.
3. fig_walk_run_speed.png: centroid of the short-time amplitude spectrum, walk vs run, per subject
   (from summary/walk_run_centroid.csv), with the run recall of full -> slow runners = walk/run errors.

Usage
  python plot_v5_figures.py --root results/v5 --data_root <folder with room_02/>
"""

import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm

# reference palette (dataviz skill): sequential blue ramp, categorical blue / orange, text inks
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
WALK, RUN = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

VARIANTS = [  # (folder suffix, label), full first, then by accuracy drop
    ("full", "full"), ("no_overlap", "no_overlap"), ("wo_speed", "wo_speed"), ("wo_mdrop", "wo_mdrop"),
    ("sym_bias", "sym_bias"), ("gate", "gate"), ("shape_mean", "shape_mean"), ("wo_shape", "wo_shape"),
    ("no_win", "no_win"), ("wo_order", "wo_order"),
]
# class ids (SSHAR 7 classes): 0 sit, 1 stand, 2 pick, 3 fall, 4 walk, 5 run, 6 static
PAIRS = [("ngồi ↔ đứng", (0, 1)), ("ngã ↔ ngồi", (3, 0)), ("cúi ↔ đứng", (2, 1)), ("cúi ↔ ngồi", (2, 0)),
         ("đi ↔ chạy", (4, 5))]
PAIRS_ROOM = {(13, 14): 0, (2, 10): 1, (3, 11): 2, (1, 9): 3, (4, 12): 4}
LABEL_MAP = {1: 0, 2: 1, 3: 2, 4: 3, 6: 4, 7: 5, 5: 6, 8: 6}


def pooled(root, variant):
    return pd.concat([pd.read_csv(os.path.join(root, f"sshar_esp_user_c{f}_{variant}", "test", "predictions.csv"))
                      for f in range(5)], ignore_index=True)


def pair_errors(d):
    a = d[d.true < 6]
    row = {}
    for name, (i, j) in PAIRS:
        row[name] = int((((a.true == i) & (a.pred == j)) | ((a.true == j) & (a.pred == i))).sum())
    row["khác"] = int((a.true != a.pred).sum()) - sum(row.values())
    row["tổng"] = int((a.true != a.pred).sum())
    return row


def fig_heatmap(root, out):
    tab = pd.DataFrame({lab: pair_errors(pooled(root, v)) for v, lab in VARIANTS}).T
    cols = [p for p, _ in PAIRS] + ["khác", "tổng"]
    tab = tab[cols]
    ratio = tab / tab.loc["full"]
    acc = {lab: 100 * (1 - tab.loc[lab, "tổng"] / 4800) for lab in tab.index}

    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    norm = LogNorm(vmin=1, vmax=8)
    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=200)
    ax.imshow(ratio.clip(lower=1).values.astype(float), cmap=cmap, norm=norm, aspect="auto")
    for (r, c), n in np.ndenumerate(tab.values):
        x = ratio.values[r, c]
        dark = norm(max(x, 1)) > 0.55
        txt = f"{n}" if r == 0 else f"{n}\n×{x:.1f}"
        ax.text(c, r, txt, ha="center", va="center", fontsize=8.5, linespacing=1.1,
                color="white" if dark else TEXT, fontweight="bold" if r == 0 else "normal")
    ax.set_xticks(range(len(cols)), cols, fontsize=10, color=TEXT)
    ax.set_yticks(range(len(tab)), [f"{lab}  ({acc[lab]:.1f} %)" for lab in tab.index], fontsize=10, color=TEXT)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-.5, len(tab)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.axhline(0.5, color=TEXT2, linewidth=1)
    ax.axvline(len(PAIRS) - 0.5, color=TEXT2, linewidth=0.8, linestyle=":")
    ax.axvline(len(PAIRS) + 0.5, color=TEXT2, linewidth=0.8, linestyle=":")
    ax.set_title("Lỗi hành động theo cặp lớp, cộng 5 fold (số lỗi; ×: so với full)",
                 fontsize=12, color=TEXT, pad=34, loc="left")
    fig.text(0.01, 0.01, "Hàng: biến thể (accuracy 6 hành động). Màu đậm hơn = nhiều lỗi hơn so với full "
             "(thang log, ×1 đến ×8).", fontsize=8.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return tab, ratio


def fig_confusion(root, out, variant="full"):
    """Confusion matrix of `variant`, pooled over 5 folds; colour = row % (recall), text = count + row %."""
    names = ["ngồi", "đứng", "cúi", "ngã", "đi", "chạy", "tĩnh"]
    d = pooled(root, variant)
    cm = np.zeros((7, 7), int)
    np.add.at(cm, (d.true.values, d.pred.values), 1)
    pct = 100 * cm / cm.sum(1, keepdims=True)

    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(8.2, 7.0), dpi=200)
    ax.imshow(pct, cmap=cmap, vmin=0, vmax=100)
    for (r, c), n in np.ndenumerate(cm):
        if n == 0:
            continue
        dark = pct[r, c] > 55
        ax.text(c, r, f"{n}\n{pct[r, c]:.1f} %" if r != c else f"{n}\n{pct[r, c]:.1f} %",
                ha="center", va="center", fontsize=8.5, linespacing=1.1,
                color="white" if dark else TEXT, fontweight="bold" if r == c else "normal")
    # groups: in-place (0-3) | move (4-5) | static (6)
    for b in (3.5, 5.5):
        ax.axhline(b, color=TEXT2, linewidth=1)
        ax.axvline(b, color=TEXT2, linewidth=1)
    # run -> walk
    ax.add_patch(plt.Rectangle((4 - 0.44, 5 - 0.44), 0.88, 0.88, fill=False, edgecolor=RUN,
                               linewidth=2.5, zorder=5))
    ax.set_xticks(range(7), names, fontsize=10, color=TEXT)
    ax.set_yticks(range(7), names, fontsize=10, color=TEXT)
    ax.set_xlabel("Dự đoán", fontsize=10, color=TEXT)
    ax.set_ylabel("Nhãn thật", fontsize=10, color=TEXT)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, 7), minor=True)
    ax.set_yticks(np.arange(-.5, 7), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)

    a = d[d.true < 6]
    err = int((a.true != a.pred).sum())
    group = lambda v: np.where(v < 4, 0, np.where(v < 6, 1, 2))
    cross = int((group(d.true.values) != group(d.pred.values)).sum())
    fig.text(0.02, 0.975, f"WiFormer, cộng 5 fold: số mẫu và % theo hàng (recall)", fontsize=12, color=TEXT, va="top")
    fig.text(0.02, 0.935, f"Nhóm: tại chỗ | di chuyển | tĩnh. Nhầm khác nhóm: {cross}/{len(d)} "
             f"({100 * cross / len(d):.1f} %). Chạy → đi: {cm[5, 4]} mẫu = {100 * cm[5, 4] / err:.0f} % "
             f"lỗi hành động (đi → chạy: {cm[4, 5]}).", fontsize=8.5, color=TEXT2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return cm


def run_recall_by_subject(root, data_root):
    """Run recall of full per subject (test samples matched to subjects by the loader order)."""
    esp = os.path.join(data_root, "room_02", "esp", "rx_00")
    pat = re.compile(r"act(\d+)_pos")
    out = {}
    for pair, f in PAIRS_ROOM.items():
        d = pd.read_csv(os.path.join(root, f"sshar_esp_user_c{f}_full", "test", "predictions.csv"))
        subj, lab = [], []
        for s in sorted(pair):
            for fn in sorted(os.listdir(os.path.join(esp, f"subject_{s:02d}"))):
                if fn.startswith("amp"):
                    subj.append(s)
                    lab.append(LABEL_MAP[int(pat.search(fn).group(1))])
        assert (np.array(lab) == d.true.values).all(), f"sample order mismatch, fold {f}"
        d["subject"] = subj
        for s in pair:
            r = d[(d.subject == s) & (d.true == 5)]
            out[s] = (100 * (r.pred == 5).mean(), int((r.pred == 4).sum()))
    return out


def fig_walk_run(root, data_root, out):
    sp = pd.read_csv(os.path.join(root, "summary", "walk_run_centroid.csv"))
    m = sp.groupby(["subject", "act"]).centroid.mean().unstack("act")
    m["gap"] = m["run"] - m["walk"]
    m = m.sort_values("gap")                                    # slowest runners at the bottom
    rec = run_recall_by_subject(root, data_root) if data_root else {}
    walk_mean = sp[sp.act == "walk"].centroid.mean()

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=200)
    y = np.arange(len(m))
    for i, (s, r) in enumerate(m.iterrows()):
        ax.plot([r.walk, r.run], [i, i], color=GRID, linewidth=3, solid_capstyle="round", zorder=1)
    ax.scatter(m.walk, y, s=70, color=WALK, edgecolor="white", linewidth=2, zorder=3, label="đi")
    ax.scatter(m.run, y, s=70, color=RUN, edgecolor="white", linewidth=2, zorder=3, label="chạy")
    ax.axvline(walk_mean, color=TEXT2, linewidth=1, linestyle="--", zorder=0)
    ax.text(walk_mean + 0.08, -0.75, f"TB lúc đi của cả nhóm ({walk_mean:.1f} Hz)", fontsize=8.5,
            color=TEXT2, va="center")
    labels = []
    for s, r in m.iterrows():
        extra = ""
        if s in rec:
            extra = f"   recall chạy {rec[s][0]:.0f} %, chạy → đi {rec[s][1]}"
        labels.append(f"người {int(s):02d}  (chạy − đi {r.gap:.1f} Hz){extra}")
    ax.set_yticks(y, labels, fontsize=9.5)
    ax.set_ylim(-1.2, len(m) - 0.5)
    for i, s in enumerate(m.index):
        lab = ax.get_yticklabels()[i]
        lab.set_color(TEXT)
        if s in rec and rec[s][1] >= 20:                        # many run -> walk errors
            lab.set_fontweight("bold")
    ax.set_xlabel("Trọng tâm phổ biên độ ngắn hạn (Hz), trung bình 80 mẫu / người", fontsize=10, color=TEXT)
    ax.tick_params(axis="x", colors=TEXT2, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.text(0.01, 0.975, "Đi và chạy theo từng người: người chạy chậm là người bị nhầm chạy → đi",
             fontsize=12, color=TEXT, va="top")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return m, rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/v5")
    p.add_argument("--data_root", default=None, help="folder with room_02/ (for the run recall per subject)")
    args = p.parse_args()
    out_dir = os.path.join(args.root, "summary")
    os.makedirs(out_dir, exist_ok=True)

    tab, ratio = fig_heatmap(args.root, os.path.join(out_dir, "fig_error_heatmap.png"))
    print(tab.to_string())
    print(fig_confusion(args.root, os.path.join(out_dir, "fig_confusion_full.png")))
    m, rec = fig_walk_run(args.root, args.data_root, os.path.join(out_dir, "fig_walk_run_speed.png"))
    print(m.round(2).to_string())
    print({k: (round(v[0], 1), v[1]) for k, v in sorted(rec.items())})
    print(f"saved: {out_dir}/fig_error_heatmap.png, fig_walk_run_speed.png")


if __name__ == "__main__":
    main()
