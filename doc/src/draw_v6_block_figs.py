"""
Detailed paper-style figures of Block 2 and Block 3 of WiFormer v6 (same style as wiformer_v6_network.svg).
Usage: python doc/src/draw_v6_block_figs.py doc
  wiformer_v6_block2.svg   attention over the (RX, subcarrier) tokens of one moment, positional bias
  wiformer_v6_block3.svg   temporal Transformer over the moments, signed bias (+ learned bias, fold 0, if
                           results/v5/sshar_cross_user/sshar_esp_user_c0_full/block3_bias.json exists)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from svglib import Fig, shade  # noqa: E402

OUT = sys.argv[1]
BIAS3_JSON = os.path.join(HERE, "..", "..", "results", "v5", "sshar_cross_user", "sshar_esp_user_c0_full",
                          "block3_bias.json")
W = 1420


def op_box(f, cx, cy, w, h, lines, fill, stroke, size=11):
    f.rect(cx - w / 2, cy - h / 2, w, h, fill, stroke, rx=6, sw=1.2, shadow=True)
    n = len(lines)
    for i, s in enumerate(lines):
        f.text(cx, cy + (i - (n - 1) / 2) * (size + 3) + size * 0.36, s, size, "middle", fill="#222")


def op_circle(f, cx, cy, sym, fill="#cfe2f3", r=13, size=15):
    f.raw(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="#444" stroke-width="1.2" filter="url(#sh)"/>')
    f.text(cx, cy + size * 0.36, sym, size, "middle", "bold", "#222")


def gelu_icon(f, cx, cy, r=14):
    f.raw(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#d9ead3" stroke="#444" stroke-width="1.2" filter="url(#sh)"/>')
    f.poly([(cx - 9, cy + 4), (cx - 3, cy + 5), (cx + 1, cy + 2), (cx + 9, cy - 7)], "#333", 1.8)


def path(f, pts, color="#444", sw=1.5, arrow=True, dash=None):
    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    m = ' marker-end="url(#ah)"' if arrow else ""
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    f.raw(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{ds}{m}/>')


def transformer_layer(f, ya, yb, accent, light, bias_panel):
    """Pre-LN Transformer layer drawn on two rows: attention (ya) and FFN (yb). Returns the output point."""
    # ---------- row A: multi-head self-attention with additive bias ----------
    x_in = 300
    f.raw(f'<circle cx="{x_in}" cy="{ya}" r="4" fill="#444"/>')
    f.text(x_in, ya - 12, "X", 12, "middle", "bold")
    f.arrow(x_in + 4, ya, 322, ya)
    op_box(f, 352, ya, 58, 30, ["LayerNorm"], "#fff2cc", "#bf9000", 10.5)
    f.arrow(381, ya, 402, ya)
    op_box(f, 436, ya, 66, 38, ["Linear", "D → 3D"], light, accent, 10.5)
    # Q, K, V
    qy, ky, vy = ya - 44, ya, ya + 44
    for lab, yy in (("Q", qy), ("K", ky), ("V", vy)):
        path(f, [(469, ya), (484, ya), (484, yy), (500, yy)], "#444", 1.3)
        f.cuboid(504, yy - 11, 7, 22, 10, shade(accent, 0.45))
        f.text(526, yy + 4, lab, 12, "start", "bold", "#333")
    f.text(520, vy + 30, "4 head, d_h = 16", 10, "middle", fill="#666")
    path(f, [(540, qy), (566, qy), (566, ya - 22), (578, ya - 22)], "#444", 1.3)
    path(f, [(540, ky), (566, ky), (566, ya - 22)], "#444", 1.3, arrow=False)
    op_box(f, 616, ya - 22, 74, 30, ["Q·Kᵀ / √d_h"], light, accent, 10.5)
    f.arrow(653, ya - 22, 680, ya - 22)
    op_circle(f, 694, ya - 22, "+", "#f4cccc")
    f.arrow(694, bias_panel[3], 694, ya - 36, "#c00000", 1.6)
    f.arrow(707, ya - 22, 728, ya - 22)
    op_box(f, 760, ya - 22, 60, 30, ["softmax"], "#fff2cc", "#bf9000", 10.5)
    f.arrow(790, ya - 22, 828, ya - 22)
    op_circle(f, 842, ya - 22, "×", "#cfe2f3")
    path(f, [(540, vy), (842, vy), (842, ya - 8)], "#444", 1.3)
    f.text(690, vy - 6, "V", 11, "middle", "bold", "#555")
    f.arrow(855, ya - 22, 880, ya - 22)
    op_box(f, 916, ya - 22, 68, 38, ["Linear", "D → D"], light, accent, 10.5)
    f.arrow(950, ya - 22, 972, ya - 22)
    op_box(f, 1002, ya - 22, 56, 30, ["Dropout"], "#eeeeee", "#888", 10.5)
    f.arrow(1030, ya - 22, 1056, ya - 22)
    op_circle(f, 1070, ya - 22, "+", "#d9ead3")
    path(f, [(x_in, ya + 4), (x_in, ya + 82), (1070, ya + 82), (1070, ya - 9)], "#777", 1.4, dash="6,4")
    f.text(690, ya + 96, "nối tắt (residual)", 10.5, "middle", fill="#777", italic=True)
    f.text(270, ya - 68, "Self-attention đa đầu", 12.5, "start", "bold", shade(accent, -0.35))
    f.text(270, ya - 52, "có bias vị trí", 12.5, "start", "bold", shade(accent, -0.35))
    # to row B
    path(f, [(1083, ya - 22), (1150, ya - 22), (1150, yb - 74), (300, yb - 74), (300, yb - 4)], "#444", 1.5)
    # ---------- row B: feed-forward ----------
    x2 = 300
    f.raw(f'<circle cx="{x2}" cy="{yb}" r="4" fill="#444"/>')
    f.arrow(x2 + 4, yb, 322, yb)
    op_box(f, 352, yb, 58, 30, ["LayerNorm"], "#fff2cc", "#bf9000", 10.5)
    f.arrow(381, yb, 410, yb)
    op_box(f, 448, yb, 70, 38, ["Linear", "D → 4D"], light, accent, 10.5)
    f.arrow(483, yb, 512, yb)
    gelu_icon(f, 527, yb)
    f.text(527, yb + 30, "GELU", 10.5, "middle", fill="#333")
    f.arrow(541, yb, 570, yb)
    op_box(f, 608, yb, 70, 38, ["Linear", "4D → D"], light, accent, 10.5)
    f.arrow(643, yb, 672, yb)
    op_box(f, 702, yb, 56, 30, ["Dropout"], "#eeeeee", "#888", 10.5)
    f.arrow(730, yb, 756, yb)
    op_circle(f, 770, yb, "+", "#d9ead3")
    path(f, [(x2, yb + 4), (x2, yb + 52), (770, yb + 52), (770, yb + 13)], "#777", 1.4, dash="6,4")
    f.text(540, yb - 48, "Mạng truyền thẳng (FFN)", 12.5, "middle", "bold", shade(accent, -0.35))
    return 783, yb


def bias_matrix_rx(f, gx, gy, cs, R=3, S=3):
    sh = {0: "#4b2f96", 1: "#8c74d0", 2: "#cfc3ef"}
    n = R * S + 1
    for i in range(n):
        for j in range(n):
            if i == 0 and j == 0:
                fill = "#3d2a7a"
            elif i == 0 or j == 0:
                fill = "#b7a6e6" if i == 0 else "#e0d8f5"
            else:
                a, b = i - 1, j - 1
                fill = sh[min(abs(a % S - b % S), 2)] if a // S == b // S else "#e2e2e2"
            f.raw(f'<rect x="{gx + j * cs}" y="{gy + i * cs}" width="{cs}" height="{cs}" fill="{fill}" '
                  f'stroke="#fff" stroke-width="0.8"/>')
    for r in range(R):
        f.rect(gx + (1 + r * S) * cs, gy + (1 + r * S) * cs, S * cs, S * cs, "none", "#5b3fa6", rx=0, sw=1.2)


def bias_matrix_signed(f, gx, gy, cs, K=7):
    neg = ["#2c5a96", "#5b8bc9", "#8fb1dd", "#bcd0ec", "#dde7f5", "#eef3fa"]
    pos = ["#a8452b", "#d06a45", "#e79a7c", "#f2c2ae", "#f9e1d7", "#fcefe9"]
    for i in range(K + 1):
        for j in range(K + 1):
            if i == 0 and j == 0:
                fill = "#6d1f3e"
            elif i == 0 or j == 0:
                fill = "#c2507a" if i == 0 else "#e7a3bd"
            else:
                d = i - j
                fill = "#555555" if d == 0 else (pos[min(d, 6) - 1] if d > 0 else neg[min(-d, 6) - 1])
            f.raw(f'<rect x="{gx + j * cs}" y="{gy + i * cs}" width="{cs}" height="{cs}" fill="{fill}" '
                  f'stroke="#fff" stroke-width="0.8"/>')


def stage_band(f, y, parts):
    for x0, x1, fill, stroke, s in parts:
        f.rect(x0, y, x1 - x0, 32, fill, stroke, rx=6, sw=1)
        f.text((x0 + x1) / 2, y + 21, s, 13, "middle", fill="#333")


# =====================================================================
def block2():
    f = Fig(W, "")
    accent, light = "#8e7cc3", "#e9e3f6"
    for x, s in [(120, "Đầu vào (một khoảnh khắc k)"), (720, "Lớp Transformer pre-LN  × 2 (bias dùng chung)"),
                 (1300, "Đầu ra")]:
        f.text(x, 28, s, 13.5, "middle", fill="#333")
    # input tokens
    f.cuboid(70, 200, 46, 14, 40, "#3d2a7a")
    f.cuboid(70, 214, 46, 160, 40, "#c9bdea")
    for k in range(1, 8):
        f.line(70, 214 + k * 20, 116, 214 + k * 20, "#8e7cc3", 0.6)
    f.text(60, 208, "CLS", 11, "end", "bold", "#3d2a7a")
    f.text(60, 300, "R·S", 11, "end", fill="#333")
    f.text(60, 314, "token", 11, "end", fill="#333")
    f.text(104, 402, "(R·S + 1) × D", 11.5, "middle", fill="#333")
    f.text(104, 418, "UT 31 × 64 · ESP 169 × 64", 10.5, "middle", fill="#666")
    f.text(104, 446, "token (rx, s) = gộp anten", 10.5, "middle", fill="#666")
    f.text(104, 460, "của Conv token (r, a, s)", 10.5, "middle", fill="#666")
    f.text(104, 474, "không có vị trí tuyệt đối", 10.5, "middle", fill="#666")
    f.fat_arrow(170, 290, 246, accent, 12)
    # layer panel
    f.panel(250, 50, 960, 560, "#faf8fe", accent, None)
    bp = (560, 64, 1010, 176)
    f.rect(bp[0], bp[1], bp[2] - bp[0], bp[3] - bp[1], "#fff", "#c00000", rx=8, sw=1.2, dash="5,4")
    f.text(bp[0] + 12, bp[1] + 20, "Bias vị trí B (mỗi head một bảng)", 12, "start", "bold", "#c00000")
    bias_matrix_rx(f, bp[0] + 14, bp[1] + 30, 8)
    tx = bp[0] + 112
    for i, (s, col) in enumerate([("B[i, j] = b_sub[h, |s_i − s_j|]   nếu cùng RX", "#4b2f96"),
                                  ("B[i, j] = c_cross[h]   nếu khác RX (chỉ khi R > 1)", "#777"),
                                  ("CLS: 3 giá trị / head (CLS→token, token→CLS, CLS→CLS)", "#7d5bc0"),
                                  ("S + 1 + 3 tham số / head; không phụ thuộc vị trí RX", "#555")]):
        f.text(tx, bp[1] + 44 + i * 18, s, 10.5, fill=col)
    out_x, out_y = transformer_layer(f, 264, 500, accent, light, bp)
    # output
    path(f, [(out_x, out_y), (1180, out_y), (1180, 290), (1236, 290)], "#444", 1.5)
    f.cuboid(1240, 214, 46, 160, 40, "#c9bdea")
    f.cuboid(1240, 200, 46, 14, 40, "#3d2a7a")
    f.rect(1232, 182, 74, 34, "none", "#c00000", rx=4, sw=1.6)
    f.text(1270, 402, "lấy CLS", 11.5, "middle", "bold", "#c00000")
    f.fat_arrow(1310, 207, 1346, "#c00000", 10)
    f.cuboid(1352, 190, 8, 34, 12, "#3d2a7a", "h_k", 12, 26)
    f.text(1360, 262, "(D = 64)", 10.5, "middle", fill="#555")
    stage_band(f, 628, [(20, 240, "#ede7f8", "#b4a7d6", "Token (RX, subcarrier) + CLS"),
                        (250, 1210, "#f4f0fb", "#8e7cc3", "Chọn kênh nhạy theo nội dung (attention + bias khoảng cách subcarrier)"),
                        (1220, 1400, "#fbe5e5", "#e6a0a0", "Gom bằng CLS")])
    f.save(os.path.join(OUT, "wiformer_v6_block2.svg"), 676)


# =====================================================================
def block3():
    f = Fig(W, "")
    accent, light = "#c2507a", "#fbe7ef"
    for x, s in [(120, "Đầu vào (chuỗi khoảnh khắc)"), (720, "Lớp Transformer pre-LN  × L₃ (bias dùng chung)"),
                 (1300, "Phân loại")]:
        f.text(x, 28, s, 13.5, "middle", fill="#333")
    # input: CLS + z_1..z_K
    f.cuboid(66, 186, 12, 44, 16, "#8d2f53")
    for i in range(6):
        f.cuboid(84 + i * 15, 186, 10, 44, 16, "#f7cf9a" if i != 3 else "#ffffff")
    f.text(72, 250, "CLS", 10.5, "middle", "bold", "#8d2f53")
    f.text(140, 250, "z_1 … z_K", 10.5, "middle", fill="#333")
    f.text(120, 288, "(K + 1) × D", 11.5, "middle", fill="#333")
    f.text(120, 304, "UT 15 × 64 · ESP 31 × 64", 10.5, "middle", fill="#666")
    f.text(120, 332, "z_k = gộp(h_k, a_k)", 10.5, "middle", fill="#666")
    f.text(120, 346, "thứ tự chỉ do bias vị trí,", 10.5, "middle", fill="#666")
    f.text(120, 360, "không có embedding tuyệt đối", 10.5, "middle", fill="#666")
    f.fat_arrow(190, 210, 246, accent, 12)
    f.panel(250, 50, 960, 560, "#fef8fa", accent, None)
    bp = (540, 64, 1160, 176)
    f.rect(bp[0], bp[1], bp[2] - bp[0], bp[3] - bp[1], "#fff", "#c00000", rx=8, sw=1.2, dash="5,4")
    f.text(bp[0] + 12, bp[1] + 20, "Bias vị trí có dấu B[i, j] = b[h, i − j]", 12, "start", "bold", "#c00000")
    bias_matrix_signed(f, bp[0] + 14, bp[1] + 30, 9)
    tx = bp[0] + 100
    for i, (s, col) in enumerate([("i: query, j: key;  i − j > 0: key ở trước", "#a8452b"),
                                  ("i − j &lt; 0: key ở sau", "#2c5a96"),
                                  ("2K − 1 giá trị / head (+3 CLS)", "#555"),
                                  ("b[+d] ≠ b[−d] → phân biệt trước / sau", "#555")]):
        f.text(tx, bp[1] + 44 + i * 18, s, 10.5, fill=col)
    # learned bias of fold 0 (if available)
    px, py, pw, ph = bp[0] + 360, bp[1] + 34, 236, 56
    if os.path.exists(BIAS3_JSON):
        d = json.load(open(BIAS3_JSON, encoding="utf-8"))
        offs, rb = d["offsets(i-j)"], d["rel_bias[h][offset]"]
        lo, hi = min(min(r) for r in rb), max(max(r) for r in rb)
        X = lambda o: px + (o - offs[0]) / (offs[-1] - offs[0]) * pw  # noqa: E731
        Y = lambda v: py + ph - (v - lo) / (hi - lo) * ph  # noqa: E731
        f.line(px, Y(0), px + pw, Y(0), "#bbb", 1, "3,3")
        f.line(X(0), py, X(0), py + ph, "#bbb", 1, "3,3")
        for h, col in enumerate(["#8d2f53", "#c2507a", "#e79a7c", "#7f7f7f"]):
            f.poly([(X(o), Y(v)) for o, v in zip(offs, rb[h])], col, 1.4)
        f.text(px, py + ph + 13, f"{offs[0]}", 9.5, "start", fill="#666")
        f.text(px + pw, py + ph + 13, f"+{offs[-1]}", 9.5, "end", fill="#666")
        f.text(X(0), py + ph + 13, "0", 9.5, "middle", fill="#666")
        f.text(px + pw / 2, py - 6, "bias học được (ESP, fold 0, 4 head) theo i − j", 10, "middle", fill="#8d2f53")
        f.text(px + 4, py + 10, "tương lai", 9.5, "start", fill="#2c5a96")
        f.text(px + pw - 4, py + 10, "quá khứ", 9.5, "end", fill="#a8452b")
    out_x, out_y = transformer_layer(f, 264, 500, accent, light, bp)
    path(f, [(out_x, out_y), (1180, out_y), (1180, 210), (1222, 210)], "#444", 1.5)
    # classifier
    f.cuboid(1226, 186, 12, 44, 16, "#8d2f53")
    f.text(1232, 250, "CLS", 10.5, "middle", "bold", "#8d2f53")
    f.fat_arrow(1250, 208, 1268, "#6fa8dc", 10)
    op_box(f, 1300, 208, 60, 30, ["LayerNorm"], "#fff2cc", "#bf9000", 10.5)
    f.arrow(1300, 224, 1300, 248)
    op_box(f, 1300, 264, 60, 30, ["Dropout"], "#eeeeee", "#888", 10.5)
    f.arrow(1300, 280, 1300, 304)
    op_box(f, 1300, 322, 70, 36, ["Linear", "D → C"], "#ddebf7", "#6fa8dc", 10.5)
    f.arrow(1300, 341, 1300, 366)
    for i, c in enumerate(["#e6b8c4", "#9dc3e6", "#c5e0b4", "#d5c4e8", "#fce5cd"]):
        f.raw(f'<circle cx="{1262 + i * 19}" cy="382" r="8" fill="{c}" stroke="#666" stroke-width="0.8"/>')
    f.text(1300, 408, "softmax → C lớp", 11, "middle", fill="#333")
    f.text(1300, 424, "loss: cross-entropy", 10.5, "middle", fill="#666")
    f.text(1300, 470, "L₃ = max(2, round(K/5))", 10.5, "middle", fill="#666")
    f.text(1300, 486, "UT-HAR 3 · ESP 6", 10.5, "middle", fill="#666")
    stage_band(f, 628, [(20, 240, "#fff2cc", "#f6b26b", "Chuỗi khoảnh khắc + CLS"),
                        (250, 1210, "#fbe9ef", "#c2507a", "Đọc chuỗi theo thứ tự (attention + bias có dấu trước / sau)"),
                        (1220, 1400, "#ddebf7", "#9dc3e6", "Phân loại")])
    f.save(os.path.join(OUT, "wiformer_v6_block3.svg"), 676)


SPEC_JSON = os.path.join(HERE, "data", "speed_spectra_room02.json")


def mini_axes(f, x, y, w, h):
    f.line(x, y + h, x + w, y + h, "#666", 1)
    f.line(x, y, x, y + h, "#666", 1)


def speed():
    import math
    f = Fig(W, "")
    blue, light = "#2f8fa6", "#e4f4f7"
    for x, s in [(110, "Đầu vào (một khoảnh khắc k)"), (560, "Phổ biên độ ngắn hạn của từng kênh (không có tham số)"),
                 (1085, "Gộp kênh"), (1320, "Đầu ra")]:
        f.text(x, 28, s, 13.5, "middle", fill="#333")
    # input segments
    f.cuboid(64, 130, 46, 150, 40, "#f4b183")
    for k in range(1, 7):
        f.line(64, 130 + k * 21, 110, 130 + k * 21, "#c98a5a", 0.6)
    f.text(100, 312, "(R·A·S) × W", 11.5, "middle", fill="#333")
    f.text(100, 328, "UT 90 × 32 · ESP 168 × 64", 10.5, "middle", fill="#666")
    f.fat_arrow(158, 205, 214, blue, 12)
    # per-channel panel
    f.panel(218, 52, 676, 290, "#f3fafc", "#6fb6c9", None)
    f.text(234, 74, "Mỗi kênh (r, a, s), cùng một phép tính cho mọi kênh", 12.5, "start", "bold", "#1d6476")
    hann = lambda t: 0.5 - 0.5 * math.cos(2 * math.pi * t)  # noqa: E731
    spec = [3.0] + [1.0 + 1.6 * math.exp(-((k - 4) / 2.6) ** 2) + 0.2 * math.cos(k) for k in range(1, 17)]
    steps = [("① Đoạn W mẫu", ["x(t), t = 1 … W", "trừ trung bình đoạn"]),
             ("② × cửa sổ Hann", ["w / mean(w): hệ số = 1", "búp phụ −31 dB"]),
             ("③ |rfft|", ["W/2 + 1 bin", "bin DC (xám) bị bỏ"]),
             ("④ log1p, bỏ DC", ["W/2 bin: fs/W … fs/2", "ESP 3.1 … 100 Hz"])]
    for i, (title, cap) in enumerate(steps):
        bx = 236 + i * 164
        f.rect(bx, 92, 144, 200, "#ffffff", "#9ac7d4", rx=8, sw=1.1, shadow=True)
        f.text(bx + 72, 114, title, 12, "middle", "bold", "#1d6476")
        px, py, pw, ph = bx + 12, 128, 120, 92
        if i == 0:
            f.wave(px, py + 6, pw, ph - 12, seed=1.3, n=50, freq=0.42, color="#2c5a96")
            f.line(px, py + ph / 2, px + pw, py + ph / 2, "#c0392b", 1.2, "5,4")
        elif i == 1:
            f.poly([(px + pw * j / 40, py + ph / 2 - (ph / 2 - 6) * hann(j / 40)) for j in range(41)], "#e08a1e", 1.3, dash="5,4")
            f.poly([(px + pw * j / 40, py + ph / 2 + (ph / 2 - 6) * hann(j / 40)) for j in range(41)], "#e08a1e", 1.3, dash="5,4")
            f.wave(px, py + 6, pw, ph - 12, seed=1.3, n=50, freq=0.42, color="#2c5a96", env=hann)
        elif i == 2:
            f.bars(px, py + 6, pw, ph - 10, spec, "#7fbccb", drop_first=False, gap=1.4)
            f.raw(f'<rect x="{px + 0.7:.1f}" y="{py + 6 + (ph - 10) * (1 - 3.0 / 3.0):.1f}" width="{pw / 17 - 1.4:.1f}" '
                  f'height="{(ph - 10):.1f}" fill="#cccccc"/>')
        else:
            f.bars(px, py + 6, pw, ph - 10, [1.4] + [math.log1p(v) * 1.6 for v in spec[1:]], blue, drop_first=True, gap=1.4)
        for j, s in enumerate(cap):
            f.text(bx + 72, 248 + j * 16, s, 10.5, "middle", fill="#444")
        if i < 3:
            f.arrow(bx + 146, 192, bx + 162, 192)
    f.fat_arrow(898, 205, 930, blue, 12)
    # stack of spectra
    f.cuboid(936, 130, 40, 150, 30, "#a9dbe5")
    for k in range(1, 7):
        f.line(936, 130 + k * 21, 976, 130 + k * 21, "#5aa9bd", 0.6)
    f.text(964, 312, "(R·A·S) × W/2", 11.5, "middle", fill="#333")
    f.fat_arrow(1000, 205, 1030, blue, 12)
    # mean over channels
    f.raw(f'<circle cx="1062" cy="205" r="26" fill="#cfe2f3" stroke="#444" stroke-width="1.2" filter="url(#sh)"/>')
    f.text(1062, 200, "mean", 12, "middle", "bold", "#1d6476")
    f.text(1062, 216, "r, a, s", 10.5, "middle", fill="#333")
    f.text(1062, 252, "trung bình mọi kênh", 10.5, "middle", fill="#333")
    f.text(1062, 266, "(không chọn kênh)", 10.5, "middle", fill="#666")
    f.arrow(1088, 205, 1110, 205)
    f.bars(1114, 176, 60, 54, [1.0 + 1.5 * math.exp(-((k - 4.6) / 2.6) ** 2) for k in range(16)], blue, gap=0.8)
    f.text(1144, 250, "W/2", 10.5, "middle", fill="#333")
    f.arrow(1178, 205, 1198, 205)
    op_box(f, 1238, 205, 72, 38, ["Linear", "W/2 → D"], light, "#6fb6c9", 10.5)
    f.fat_arrow(1276, 205, 1300, blue, 10)
    f.cuboid(1306, 186, 8, 38, 14, "#76c5d6", "a_k", 12, 24)
    f.text(1318, 262, "(D = 64)", 10.5, "middle", fill="#555")
    f.text(1238, 300, "tham số: ESP 2 112 · UT 1 088", 10.5, "middle", fill="#666")

    # ---- inset A: real class-mean spectra ----
    iy, ih = 372, 236
    f.panel(20, iy, 700, ih, "#ffffff", "#c00000", None, dash="5,4")
    f.text(34, iy + 22, "(A) Phổ trung bình theo lớp, như nhánh tốc độ tính (SSHAR-ESP room_02, 10 người)", 12.5,
           "start", "bold", "#c00000")
    if os.path.exists(SPEC_JSON):
        d = json.load(open(SPEC_JSON, encoding="utf-8"))
        fr, M, names = d["freqs_hz"], d["mean_log_spec"], d["classes"]
        # left: spectra of a few classes
        px, py, pw, ph = 70, iy + 52, 290, 130
        mini_axes(f, px, py, pw, ph)
        show = [(4, "#2c7bb6", "đi"), (5, "#d7191c", "chạy"), (0, "#7b3294", "ngồi xuống"), (6, "#888888", "tĩnh")]
        lo = min(min(M[c]) for c, _, _ in show)
        hi = max(max(M[c]) for c, _, _ in show)
        X = lambda v: px + (v - fr[0]) / (fr[-1] - fr[0]) * pw  # noqa: E731
        Y = lambda v: py + ph - (v - lo) / (hi - lo) * ph  # noqa: E731
        for k, (c, col, lab) in enumerate(show):
            f.poly([(X(a), Y(b)) for a, b in zip(fr, M[c])], col, 1.8)
            f.rect(px + pw + 14, py + 6 + k * 18, 12, 4, col, "none", rx=0, sw=0)
            f.text(px + pw + 30, py + 12 + k * 18, lab, 10.5, fill="#333")
        for v in (3.125, 50, 100):
            f.text(X(v), py + ph + 14, f"{v:g}", 10, "middle", fill="#666")
        f.text(px + pw / 2, py + ph + 30, "tần số (Hz)", 10.5, "middle", fill="#555")
        f.text(px - 8, py + ph / 2, "log1p|rfft|", 10.5, "middle", fill="#555", rotate=-90)
        f.text(px + pw / 2, py - 10, "tĩnh: phổ phẳng (nhiễu); có chuyển động: dồn về tần số thấp", 10.5, "middle", fill="#555")
        # right: run - walk
        qx, qy, qw, qh = 470, iy + 52, 220, 130
        diff = [a - b for a, b in zip(M[5], M[4])]
        m = max(abs(v) for v in diff)
        Xq = lambda v: qx + (v - fr[0]) / (fr[-1] - fr[0]) * qw  # noqa: E731
        Yq = lambda v: qy + qh / 2 - v / m * (qh / 2 - 6)  # noqa: E731
        f.line(qx, qy + qh / 2, qx + qw, qy + qh / 2, "#999", 1, "3,3")
        f.line(qx, qy, qx, qy + qh, "#666", 1)
        bw = qw / len(fr)
        for a, v in zip(fr, diff):
            col = "#d7191c" if v > 0 else "#2c7bb6"
            y0, y1 = sorted((Yq(0), Yq(v)))
            f.raw(f'<rect x="{Xq(a) - bw / 2 + 0.5:.1f}" y="{y0:.1f}" width="{bw - 1:.1f}" height="{y1 - y0:.1f}" fill="{col}"/>')
        for v in (3.125, 50, 100):
            f.text(Xq(v), qy + qh + 14, f"{v:g}", 10, "middle", fill="#666")
        f.text(qx + qw / 2, qy - 10, "chạy − đi", 11, "middle", "bold", "#333")
        f.text(qx + qw / 2, qy + qh + 30, "chạy cao hơn ở 41–90 Hz, thấp hơn ở 9–38 Hz", 10.5, "middle", fill="#555")
        f.text(34, iy + ih - 12, "Đỉnh nhỏ tại 50 Hz có ở mọi lớp (có thể là nhiễu phần cứng / điện lưới), không mang thông tin lớp.",
               10, "start", fill="#888")
    # ---- inset B: role in the model ----
    bx0 = 736
    f.panel(bx0, iy, 664, ih, "#ffffff", "#1d6476", None, dash="5,4")
    f.text(bx0 + 14, iy + 22, "(B) Vai trò trong mô hình (SSHAR-ESP, chéo người)", 12.5, "start", "bold", "#1d6476")
    lines = [("Ý nghĩa vật lý:", "bold"),
             ("tần số dao động biên độ ∝ tốc độ thay đổi độ dài đường phản xạ (CARM);", "normal"),
             ("chỉ dùng biên độ → không có dấu (lại gần / ra xa), không phải phổ Doppler.", "normal"),
             ("Vì sao trung bình mọi kênh: tốc độ là đại lượng chung cho mọi kênh → giảm nhiễu.", "normal"),
             ("Knock-out (7 lớp, 5 fold): chỉ nhánh tốc độ 87.8–94.6 %; chỉ nhánh hình dạng 32–80 %.", "normal"),
             ("Bỏ nhánh tốc độ (wo_speed): −1.85 điểm; lỗi đi ↔ chạy 180 → 235.", "normal"),
             ("Trọng tâm phổ đi / chạy: room_02 29.5 / 33.3 Hz, nhưng room_01 34.3 / 36.4 Hz", "normal"),
             ("→ đặc trưng bị dịch theo phòng: nguồn lỗi chính khi chuyển phòng.", "normal")]
    for i, (s, wt) in enumerate(lines):
        f.text(bx0 + 18, iy + 50 + i * 22, s, 11.5, "start", wt, "#333")
    stage_band(f, iy + ih + 20, [(20, 160, "#fbe5d6", "#f4b183", "Đoạn W"),
                                 (218, 894, "#e4f4f7", "#6fb6c9", "Phổ biên độ ngắn hạn của từng kênh"),
                                 (910, 1190, "#ddebf7", "#9dc3e6", "Gộp kênh (trung bình)"),
                                 (1200, 1400, "#d9f2f2", "#76c5d6", "Biểu diễn tốc độ a_k")])
    f.save(os.path.join(OUT, "wiformer_v6_speed_detail.svg"), iy + ih + 66)


block2()
block3()
speed()
print("ok")
