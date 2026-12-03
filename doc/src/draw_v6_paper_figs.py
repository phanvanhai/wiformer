"""
Paper-style figures of WiFormer v6 (style of the AMCS-TCN paper: stage panels, 3D tensor blocks,
zoom insets, stage band). Usage: python doc/src/draw_v6_paper_figs.py doc
  wiformer_v6_flowchart.svg     recognition flowchart (acquisition -> preprocessing -> features -> class)
  wiformer_v6_network.svg       network architecture with tensor blocks and zoom insets of Block 2 / Block 3
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svglib import Fig, shade  # noqa: E402

OUT = sys.argv[1]

C_IN, C_NORM, C_MOM = "#9dc3e6", "#a9d18e", "#c9b6e4"
C_SHAPE, C_CONV, C_TOK = "#f4b183", "#f8cbad", "#b4a7d6"
C_B2, C_SPEED, C_FUSE, C_B3, C_OUT = "#8e7cc3", "#76c5d6", "#f6b26b", "#e06c9f", "#6fa8dc"


def box(f, cx, cy, w, h, lines, size=12.5, fill="#ffffff", stroke="#8a8a8a", bold_first=False, color="#222"):
    f.rect(cx - w / 2, cy - h / 2, w, h, fill, stroke, rx=7, sw=1.2, shadow=True)
    n = len(lines)
    for i, s in enumerate(lines):
        y = cy + (i - (n - 1) / 2) * (size + 4) + size * 0.36
        f.text(cx, y, s, size, "middle", "bold" if (bold_first and i == 0) else "normal", color)


# =====================================================================
# Fig. A - recognition flowchart
# =====================================================================
def flowchart():
    W = 1240
    f = Fig(W, "")
    top, H = 46, 270
    # 1. acquisition
    f.panel(20, top, 180, H, "#fbe7ea", "#e39aa5", "Thu CSI")
    f.router(110, 88, 1.0)
    f.text(110, 120, "TX", 13, "middle", "bold", "#555")
    f.person(118, 196, 1.15)
    f.router(110, 268, 1.0)
    f.text(110, 300, "RX (3 bộ thu)", 12, "middle", "bold", "#555")
    f.fat_arrow(206, top + H / 2, 238, "#70ad47", h=20, hollow=True)
    # 2. preprocessing
    f.panel(244, top, 230, H, "#eaf4e2", "#9cc58a", "Tiền xử lý")
    cx = 359
    box(f, cx, 96, 190, 40, ["Biên độ CSI (R·A·S) × T"])
    box(f, cx, 181, 190, 52, ["Chuẩn hoá theo mẫu", "(z-score theo RX)"])
    box(f, cx, 268, 190, 52, ["Cắt K khoảnh khắc", "W ≈ 0.3 s, chồng 50 %"])
    f.arrow(cx, 116, cx, 153)
    f.arrow(cx, 207, cx, 240)
    f.fat_arrow(480, top + H / 2, 512, "#2e75b6", h=20, hollow=True)
    # 3. features
    f.panel(518, top, 480, H, "#e2f1f8", "#7fbfd8", "Trích xuất đặc trưng")
    box(f, 628, 112, 196, 70, ["Nhánh hình dạng", "Conv1d mỗi kênh → gộp anten", "→ attention (RX, sub)"],
        12, bold_first=True)
    box(f, 628, 250, 196, 70, ["Nhánh tốc độ", "phổ biên độ (Hann)", "→ trung bình mọi kênh"], 12, bold_first=True)
    f.text(628, 188, "mỗi khoảnh khắc k = 1 … K", 11, "middle", fill="#1d6476", italic=True)
    box(f, 806, 181, 120, 62, ["Gộp theo", "khoảnh khắc", "+ modality dropout"], 11.5, bold_first=True)
    box(f, 936, 181, 104, 62, ["Transformer", "thời gian", "bias có dấu"], 11.5, bold_first=True)
    f.curve(726, 112, 760, 160)
    f.curve(726, 250, 760, 202)
    f.arrow(866, 181, 882, 181)
    f.fat_arrow(1004, top + H / 2, 1036, "#c00000", h=20, hollow=True)
    # 4. classification
    f.panel(1042, top, 178, H, "#fdf2d9", "#e6c06a", "Phân loại")
    box(f, 1131, 145, 140, 52, ["LayerNorm → Linear", "→ softmax"])
    box(f, 1131, 245, 140, 40, ["Nhãn hành động"], fill="#fff7e0")
    f.arrow(1131, 171, 1131, 223)
    f.save(os.path.join(OUT, "wiformer_v6_flowchart.svg"), top + H + 14)


# =====================================================================
# Fig. B - network architecture (tensor blocks + zoom insets)
# =====================================================================
def network():
    W = 1460
    f = Fig(W, "")
    # column headers
    for x, s in [(70, "Dữ liệu vào"), (195, "Chuẩn hoá"), (318, "Khoảnh khắc")]:
        f.text(x, 30, s, 13.5, "middle", fill="#333")
    # ---- input / normalisation / moments ----
    f.cuboid(30, 250, 64, 120, 44, C_IN, "CSI biên độ\n(R·A·S) × T")
    f.fat_arrow(124, 310, 152, "#5b8bc9")
    f.cuboid(156, 250, 64, 120, 44, C_NORM, "theo mẫu\n(z-score theo RX)")
    f.fat_arrow(250, 310, 278, "#5b8bc9")
    for i in range(5):
        f.cuboid(284 + i * 11, 250 - i * 0, 12, 120, 44, shade(C_MOM, -0.05 * (i % 2)))
    f.text(330, 400, "K khoảnh khắc", 11, "middle", fill="#333")
    f.text(330, 414, "(R·A·S) × W", 11, "middle", fill="#333")
    # split to the two lanes
    f.curve(372, 280, 404, 196, "#444")
    f.curve(372, 340, 404, 486, "#444")

    # ---- lane 1: shape branch ----
    L1y, L1h = 62, 266
    f.panel(392, L1y, 640, L1h, "#fdf5ef", "#e3a271", None)
    f.text(408, L1y + 22, "Nhánh hình dạng  (mỗi khoảnh khắc k)", 13.5, "start", "bold", "#a75c10")
    cy = 196
    f.cuboid(416, cy - 30, 10, 60, 12, C_SHAPE, "đoạn W\nmỗi kênh", 10.5, 26)
    f.fat_arrow(440, cy, 462, "#e3a271", 10)
    f.cuboid(466, cy - 28, 6, 56, 22, C_CONV)
    f.cuboid(494, cy - 22, 9, 44, 34, C_CONV)
    f.cuboid(530, cy - 22, 9, 44, 34, C_CONV)
    f.text(512, cy + 52, "Conv1d ×3", 10.5, "middle", fill="#333")
    f.text(512, cy + 65, "BN + GELU", 10.5, "middle", fill="#333")
    f.fat_arrow(566, cy, 586, "#e3a271", 10)
    f.cuboid(590, cy - 14, 6, 28, 18, C_CONV)
    f.text(602, cy + 52, "Pool + Linear", 10.5, "middle", fill="#333")
    f.text(602, cy + 65, "→ token D", 10.5, "middle", fill="#333")
    # antenna merge: A token blocks -> 1
    for i, dy in enumerate((-32, 0, 32)):
        f.cuboid(640, cy + dy - 11, 6, 22, 14, C_TOK)
        f.text(634, cy + dy + 4, f"a{i}", 10, "end", fill="#555")
        f.curve(656, cy + dy - 2, 704, cy - 2, "#8e7cc3", 1.2, arrow=(i == 1))
    f.cuboid(708, cy - 13, 7, 26, 16, C_TOK)
    f.text(690, cy + 52, "Gộp anten", 10.5, "middle", "bold", "#5b3fa6")
    f.text(690, cy + 65, "Linear(A·D → D)", 10.5, "middle", fill="#333")
    f.text(690, cy + 78, "(A = 1: đồng nhất)", 10, "middle", fill="#777")
    f.fat_arrow(736, cy, 756, "#8e7cc3", 10)
    # token set (R·S tokens + CLS)
    gx, gy, cs = 762, cy - 36, 13
    for r in range(5):
        for c in range(4):
            fill = "#5b3fa6" if (r == 0 and c == 0) else "#d9d2ee"
            f.raw(f'<rect x="{gx + c * (cs + 3)}" y="{gy + r * (cs + 3)}" width="{cs}" height="{cs}" rx="2" '
                  f'fill="{fill}" stroke="#666" stroke-width="0.6"/>')
    f.text(gx + 30, cy + 52, "R·S token", 10.5, "middle", fill="#333")
    f.text(gx + 30, cy + 65, "+ CLS", 10.5, "middle", fill="#333")
    f.fat_arrow(832, cy, 852, "#8e7cc3", 10)
    b2x, b2y = 858, cy - 46
    f.cuboid(b2x, b2y, 40, 92, 30, C_B2)
    f.rect(b2x - 8, b2y - 26, 74, 118, "none", "#c00000", rx=6, sw=1.4, dash="5,4")
    f.text(b2x + 62, b2y - 30, "(A)", 12, "end", "bold", "#c00000")
    f.text(b2x + 29, cy + 64, "Khối 2", 11, "middle", "bold", "#5b3fa6")
    f.text(b2x + 29, cy + 78, "attention × 2 lớp", 10.5, "middle", fill="#333")
    f.fat_arrow(926, cy, 954, "#8e7cc3", 10)
    f.cuboid(960, cy - 18, 8, 36, 14, C_B2, "h_k", 11.5, 22)

    # ---- lane 2: speed branch ----
    L2y, L2h = 392, 190
    f.panel(392, L2y, 640, L2h, "#eef8fa", "#6fb6c9", None)
    f.text(408, L2y + 22, "Nhánh tốc độ  (mỗi khoảnh khắc k)", 13.5, "start", "bold", "#1d6476")
    cy2 = 488
    f.cuboid(416, cy2 - 30, 10, 60, 12, C_SHAPE, "đoạn W\nmỗi kênh", 10.5, 26)
    f.fat_arrow(440, cy2, 462, "#6fb6c9", 10)
    # Hann window panel
    hx, hy = 468, cy2 - 30
    f.rect(hx, hy, 78, 60, "#ffffff", "#9ac7d4", rx=5, sw=1)
    hann = lambda t: 0.5 - 0.5 * math.cos(2 * math.pi * t)  # noqa: E731
    f.poly([(hx + 6 + 66 * j / 40, hy + 52 - 42 * hann(j / 40)) for j in range(41)], "#e08a1e", 1.4)
    f.wave(hx + 6, hy + 10, 66, 40, seed=1.3, n=40, freq=0.6, color="#2c5a96", sw=1, env=hann)
    f.text(hx + 39, cy2 + 48, "− trung bình", 10.5, "middle", fill="#333")
    f.text(hx + 39, cy2 + 61, "× Hann", 10.5, "middle", fill="#333")
    f.fat_arrow(552, cy2, 572, "#6fb6c9", 10)
    spec = [3.0] + [1.0 + 1.6 * math.exp(-((k - 4) / 2.6) ** 2) + 0.2 * math.cos(k) for k in range(1, 13)]
    f.bars(578, cy2 - 26, 80, 52, spec, "#2f8fa6", drop_first=True, gap=1.2)
    f.text(618, cy2 + 48, "log1p|rfft|", 10.5, "middle", fill="#333")
    f.text(618, cy2 + 61, "bỏ DC → W/2 bin", 10.5, "middle", fill="#333")
    f.fat_arrow(666, cy2, 686, "#6fb6c9", 10)
    for i in range(4):
        f.cuboid(694 + i * 7, cy2 - 24 + i * 0, 6, 48, 10, shade(C_SPEED, 0.1 * (i % 2)))
    f.text(722, cy2 + 48, "R·A·S phổ", 10.5, "middle", fill="#333")
    f.fat_arrow(752, cy2, 784, "#6fb6c9", 10)
    f.text(768, cy2 - 12, "mean", 10.5, "middle", "bold", "#1d6476")
    f.cuboid(790, cy2 - 24, 6, 48, 10, C_SPEED)
    f.text(800, cy2 + 48, "trung bình", 10.5, "middle", fill="#333")
    f.text(800, cy2 + 61, "mọi kênh", 10.5, "middle", fill="#333")
    f.fat_arrow(816, cy2, 846, "#6fb6c9", 10)
    f.cuboid(852, cy2 - 20, 8, 40, 14, C_SPEED)
    f.text(862, cy2 + 48, "Linear", 10.5, "middle", fill="#333")
    f.text(862, cy2 + 61, "(W/2 → D)", 10.5, "middle", fill="#333")
    f.fat_arrow(878, cy2, 954, "#6fb6c9", 10)
    f.cuboid(960, cy2 - 18, 8, 36, 14, C_SPEED, "a_k", 11.5, 22)

    # ---- fusion, sequence, Block 3, classifier ----
    fx, fyc = 1062, 342
    f.curve(982, cy - 14, fx, fyc - 30, "#444")
    f.curve(982, cy2 - 14, fx, fyc + 30, "#444")
    f.cuboid(fx, fyc - 40, 14, 80, 26, C_FUSE)
    f.text(fx + 14, fyc + 64, "Gộp", 11, "middle", "bold", "#9a5a0a")
    f.text(fx + 14, fyc + 78, "Linear(2D → D)", 10.5, "middle", fill="#333")
    f.text(fx + 14, fyc + 92, "+ modality dropout", 10.5, "middle", fill="#333")
    f.fat_arrow(1100, fyc, 1122, "#e08a1e", 10)
    for i in range(5):
        f.cuboid(1128 + i * 15, fyc - 18, 8, 36, 12, shade(C_FUSE, 0.25))
    f.text(1166, fyc + 46, "z_1 … z_K", 11, "middle", fill="#333")
    f.fat_arrow(1214, fyc, 1236, "#c2507a", 10)
    b3x, b3y = 1242, fyc - 58
    f.cuboid(b3x, b3y, 44, 116, 36, C_B3)
    f.rect(b3x - 8, b3y - 28, 82, 152, "none", "#c00000", rx=6, sw=1.4, dash="5,4")
    f.text(b3x + 70, b3y - 32, "(B)", 12, "end", "bold", "#c00000")
    f.text(b3x + 33, fyc + 84, "Khối 3", 11, "middle", "bold", "#8d2f53")
    f.text(b3x + 33, fyc + 98, "Transformer thời gian", 10.5, "middle", fill="#333")
    f.text(b3x + 33, fyc + 112, "L₃ lớp, bias có dấu", 10.5, "middle", fill="#333")
    f.fat_arrow(1312, fyc, 1332, "#c2507a", 10)
    f.cuboid(1338, fyc - 18, 8, 36, 12, "#c2507a")
    f.text(1346, fyc + 46, "CLS", 11, "middle", fill="#333")
    f.fat_arrow(1362, fyc, 1382, "#6fa8dc", 10)
    for i, c in enumerate(["#e6b8c4", "#9dc3e6", "#c5e0b4", "#d5c4e8"]):
        f.raw(f'<circle cx="1404" cy="{fyc - 39 + i * 26}" r="10" fill="{c}" stroke="#666" stroke-width="0.8"/>')
    f.text(1404, fyc + 74, "Linear", 10.5, "middle", fill="#333")
    f.text(1404, fyc + 88, "softmax (C)", 10.5, "middle", fill="#333")
    for x, s in [(1076, "Gộp"), (1166, "Chuỗi"), (1272, "Thứ tự"), (1404, "Đầu ra")]:
        f.text(x, 30, s, 13.5, "middle", fill="#333")

    # ---- inset A: Block 2 ----
    iy, ih = 640, 236
    ax0, ax1 = 392, 878
    f.panel(ax0, iy, ax1 - ax0, ih, "#ffffff", "#c00000", None, dash="5,4")
    f.text(ax0 + 14, iy + 22, "(A) Khối 2: attention trên các token (RX, subcarrier)", 13, "start", "bold", "#5b3fa6")
    tx = f.tokens(ax0 + 150, iy + 40, ["CLS", "t₁", "t₂", "t₃", "…", "t_RS"], "#d9d2ee", w=30, h=22, gap=6,
                  special={"CLS": ("#5b3fa6", "#fff")}, size=10)
    for k, s in enumerate(["Transformer layer (pre-LN, 4 head)", "Transformer layer (pre-LN, 4 head)"]):
        f.rect(ax0 + 30, iy + 82 + k * 40, 240, 30, "#efeafa", "#8e7cc3", rx=6, sw=1)
        f.text(ax0 + 150, iy + 101 + k * 40, s, 11, "middle")
    f.arrow(ax0 + 150, iy + 62, ax0 + 150, iy + 80)
    f.arrow(ax0 + 150, iy + 112, ax0 + 150, iy + 120)
    f.arrow(ax0 + 150, iy + 152, ax0 + 150, iy + 174)
    f.text(ax0 + 150, iy + 190, "CLS → h_k", 11.5, "middle", "bold", "#5b3fa6")
    f.text(ax0 + 150, iy + 214, "chọn kênh nhạy theo nội dung, bất biến khi hoán vị RX", 10.5, "middle", fill="#555")
    # bias matrix 3 RX x 3 sub
    gx, gy, cs = ax0 + 320, iy + 50, 13
    sh = {0: "#4b2f96", 1: "#8c74d0", 2: "#cfc3ef"}
    for i in range(9):
        for j in range(9):
            fill = sh[abs(i % 3 - j % 3)] if i // 3 == j // 3 else "#e2e2e2"
            f.raw(f'<rect x="{gx + j * cs}" y="{gy + i * cs}" width="{cs}" height="{cs}" fill="{fill}" '
                  f'stroke="#fff" stroke-width="0.8"/>')
    f.text(gx + 4.5 * cs, gy - 8, "bias attention", 10.5, "middle", fill="#5b3fa6")
    f.text(gx, gy + 9 * cs + 16, "■ cùng RX: b_sub[|Δs|]", 10.5, fill="#6c55b8")
    f.text(gx, gy + 9 * cs + 30, "■ khác RX: c_cross", 10.5, fill="#999")

    # ---- inset B: Block 3 ----
    bx0, bx1 = 900, 1440
    f.panel(bx0, iy, bx1 - bx0, ih, "#ffffff", "#c00000", None, dash="5,4")
    f.text(bx0 + 14, iy + 22, "(B) Khối 3: Transformer thời gian với bias có dấu", 13, "start", "bold", "#8d2f53")
    f.tokens(bx0 + 160, iy + 40, ["CLS", "z₁", "z₂", "z₃", "…", "z_K"], "#f3c6d6", w=30, h=22, gap=6,
             special={"CLS": ("#c2507a", "#fff")}, size=10)
    f.rect(bx0 + 40, iy + 82, 240, 30, "#fbe9ef", "#c2507a", rx=6, sw=1)
    f.text(bx0 + 160, iy + 101, "Transformer layer × L₃", 11, "middle")
    f.arrow(bx0 + 160, iy + 62, bx0 + 160, iy + 80)
    f.arrow(bx0 + 160, iy + 112, bx0 + 160, iy + 134)
    f.text(bx0 + 160, iy + 150, "CLS → LayerNorm → Linear → C lớp", 11.5, "middle", "bold", "#8d2f53")
    f.text(bx0 + 160, iy + 176, "L₃ = max(2, round(K/5)): UT 3, ESP 6", 10.5, "middle", fill="#555")
    f.text(bx0 + 160, iy + 194, "b[i − j] ≠ b[j − i] → phân biệt trước / sau", 10.5, "middle", fill="#555")
    K = 6
    gx, gy, cs = bx0 + 340, iy + 50, 17
    neg = ["#2c5a96", "#5b8bc9", "#8fb1dd", "#bcd0ec", "#dde7f5"]
    pos = ["#a8452b", "#d06a45", "#e79a7c", "#f2c2ae", "#f9e1d7"]
    for i in range(K):
        for j in range(K):
            d = i - j
            fill = "#555555" if d == 0 else (pos[min(d, 5) - 1] if d > 0 else neg[min(-d, 5) - 1])
            f.raw(f'<rect x="{gx + j * cs}" y="{gy + i * cs}" width="{cs}" height="{cs}" fill="{fill}" '
                  f'stroke="#fff" stroke-width="0.8"/>')
    f.text(gx + K * cs / 2, gy - 8, "bias b[i − j]", 10.5, "middle", fill="#8d2f53")
    f.text(gx, gy + K * cs + 16, "■ key ở trước", 10.5, fill="#a8452b")
    f.text(gx, gy + K * cs + 30, "■ key ở sau", 10.5, fill="#2c5a96")

    # ---- notation box (bottom-left) ----
    f.rect(20, iy, 356, ih, "#fafafa", "#bbb", rx=10, sw=1)
    f.text(36, iy + 22, "Kích thước", 13, "start", "bold", "#444")
    rows = [("", "SSHAR-ESP", "UT-HAR"), ("R × A × S", "3 × 1 × 56", "1 × 3 × 30"), ("T (fs)", "1000 (200 Hz)", "250 (125 Hz)"),
            ("W / stride", "64 / 32", "32 / 16"), ("K", "30", "14"), ("D, head", "64, 4", "64, 4"),
            ("Khối 2 / Khối 3", "2 / 6 lớp", "2 / 3 lớp"), ("Tham số", "453K", "314K")]
    for i, r in enumerate(rows):
        y = iy + 48 + i * 23
        for j, (x, s) in enumerate(zip((36, 170, 276), r)):
            f.text(x, y, s, 11.5, "start", "bold" if i == 0 or j == 0 else "normal", "#333")

    # ---- stage band ----
    by = iy + ih + 22
    for x0, x1, fill, stroke, s in [(20, 376, "#e2efda", "#a9d18e", "Tiền xử lý"),
                                    (392, 1032, "#fbe5d6", "#f4b183", "Trích xuất đặc trưng theo khoảnh khắc"),
                                    (1046, 1300, "#fadbe8", "#e06c9f", "Mô hình hoá thời gian"),
                                    (1314, 1440, "#ddebf7", "#9dc3e6", "Phân loại")]:
        f.rect(x0, by, x1 - x0, 32, fill, stroke, rx=6, sw=1)
        f.text((x0 + x1) / 2, by + 21, s, 13, "middle", fill="#333")
    f.save(os.path.join(OUT, "wiformer_v6_network.svg"), by + 46)


flowchart()
network()
print("ok")
