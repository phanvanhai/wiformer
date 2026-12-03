import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svglib import Fig, PAL  # noqa: E402

OUT = sys.argv[1]
W = 900


# =====================================================================
# 0. overview
# =====================================================================
def overview():
    f = Fig(W, "WiFormer v6 — tổng quan",
            "Một hành động = chuỗi các khoảnh khắc ngắn; mỗi khoảnh khắc nhìn hai khía cạnh: hình dạng và tốc độ")
    # input heatmap
    f.block(60, 80, 250, 170, "in", "Đầu vào: biên độ CSI")
    hx, hy, rows, cols, cw, ch = 82, 118, 14, 36, 5.6, 6.2
    for r in range(rows):
        for c in range(cols):
            v = 0.5 + 0.5 * math.sin(c * 0.33 + r * 0.6) * math.cos(c * 0.07 - r * 0.2)
            col = f"rgb({int(225 - 150 * v)},{int(235 - 110 * v)},{int(250 - 40 * v)})"
            f.raw(f'<rect x="{hx + c * cw:.1f}" y="{hy + r * ch:.1f}" width="{cw:.1f}" height="{ch:.1f}" fill="{col}"/>')
    f.text(hx - 6, hy + rows * ch / 2, "kênh", 11, "middle", fill="#2c5a96", rotate=-90)
    f.text(hx + cols * cw / 2, hy + rows * ch + 16, "thời gian (T mẫu) →", 11, "middle", fill="#2c5a96")
    f.text(185, 238, "(R·A·S, T)   UT 90 × 250 · ESP 168 × 1000", 11, "middle", fill="#555")
    f.arrow(310, 165, 348, 165)
    # normalisation
    t = f.block(350, 80, 490, 170, "norm", "Chuẩn hoá theo mẫu")
    f.text(368, 132, "norm = sub (mặc định, kiến trúc chính):", 12.5, weight="bold")
    f.text(380, 152, "trừ trung bình theo thời gian của mỗi (RX, anten, sub);", 12.5)
    f.text(380, 171, "chia một std cho mỗi (mẫu, RX) → bỏ mức biên độ tĩnh", 12.5)
    f.text(368, 201, "norm = none: min-max toàn cục theo tập train (như AMCS-TCN)", 12.5, weight="bold")
    f.text(380, 221, "→ giữ mức biên độ; UT-HAR: nonorm, SSHAR: minmax (so sánh chuẩn hoá)", 12.5)
    f.arrow(W / 2, 250, W / 2, 276)

    # windows
    f.block(60, 278, 780, 132, "norm", "Cắt thành K khoảnh khắc chồng nhau một nửa")
    x0, x1, ly = 110, 790, 360
    f.line(x0, ly, x1, ly, "#3d4f69", 2)
    f.arrow(x1 - 2, ly, x1 + 8, ly, "#3d4f69")
    f.text(x1 + 12, ly + 4, "t", 12, fill="#3d4f69")
    ww = 96
    cols_ = ["#5b8bc9", "#c2507a"]
    starts = [x0 + i * ww / 2 for i in range(6)]
    for i, s in enumerate(starts):
        yy = ly - 26 if i % 2 == 0 else ly + 6
        f.rect(s, yy, ww, 20, "none", cols_[i % 2], rx=3, sw=1.6)
        f.text(s + ww / 2, yy + 14, f"k = {i + 1}", 11, "middle", fill=cols_[i % 2])
    f.text(x0 + 6 * ww / 2 + ww / 2 + 30, ly - 10, "…", 16, "middle")
    s = x1 - ww - 20
    f.rect(s, ly - 26, ww, 20, "none", "#5b8bc9", rx=3, sw=1.6)
    f.text(s + ww / 2, ly - 12, "k = K", 11, "middle", fill="#5b8bc9")
    f.text(78, 398, "W = bội của 16 gần 0.3·fs,  stride = W/2,  K = (T − W)/stride + 1", 12.5)
    f.text(822, 398, "UT: W 32, K 14  ·  ESP: W 64, K 30", 12.5, "end", fill="#555")

    # two branches
    f.curve(W / 2, 410, 250, 452)
    f.curve(W / 2, 410, 650, 452)
    by, bh = 454, 168
    f.block(60, by, 380, bh, "b2", "Nhánh hình dạng")
    for i, s in enumerate(["Khối 1: Conv1d trên từng kênh (dùng chung)",
                           "Gộp anten của cùng (RX, sub): Linear(A·D → D)",
                           "Khối 2: attention trên R·S token + CLS,",
                           "   bias |Δs| (cùng RX), c_cross (khác RX)",
                           "→ chọn kênh nhạy theo nội dung"]):
        f.text(78, by + 52 + i * 21, s, 12.5)
    f.pill(250, by + bh - 4, 120, 28, "h_k (64)", "b2")
    f.block(460, by, 380, bh, "speed", "Nhánh tốc độ")
    for i, s in enumerate(["Trừ trung bình đoạn, nhân cửa sổ Hann",
                           "log1p|rfft|, bỏ DC → W/2 bin tần số",
                           "Trung bình phổ trên mọi kênh",
                           "Linear(W/2 → D)",
                           "→ tốc độ thay đổi biên độ, chung mọi kênh"]):
        f.text(478, by + 52 + i * 21, s, 12.5)
    f.pill(650, by + bh - 4, 120, 28, "a_k (64)", "speed")
    f.text(36, by + bh / 2, "lặp cho mỗi khoảnh khắc k = 1 … K", 12, "middle", "bold", "#555", rotate=-90)
    f.line(48, by + 4, 48, by + 300, "#888", 1.4)

    # fusion
    fy = by + bh + 40
    f.curve(250, by + bh + 10, W / 2 - 60, fy)
    f.curve(650, by + bh + 10, W / 2 + 60, fy)
    f.block(170, fy, 560, 76, "fuse")
    f.text(W / 2, fy + 28, "Gộp theo khoảnh khắc:  z_k = Linear(2D → D)( [ h_k ‖ a_k ] )", 14, "middle", "bold", PAL["fuse"][2])
    f.text(W / 2, fy + 52, "khi train: h = 0 cho cả mẫu với xác suất 0.5 (modality dropout)", 12.5, "middle")
    f.arrow(W / 2, fy + 76, W / 2, fy + 104)

    # block 3
    b3y = fy + 106
    f.block(60, b3y, 780, 120, "b3", "Khối 3 — Transformer theo thời gian")
    f.tokens(W / 2, b3y + 40, ["CLS", "z_1", "z_2", "z_3", "…", "z_K"], "#f3c6d6",
             special={"CLS": ("#c2507a", "#fff")})
    f.text(W / 2, b3y + 90, "bias có dấu b[i − j] (phân biệt trước / sau);  số lớp = max(2, round(K/5)):  UT 3 · ESP 6",
           12.5, "middle")
    f.arrow(W / 2, b3y + 120, W / 2, b3y + 146)

    # classifier
    cy = b3y + 166
    f.pill(W / 2, cy, 520, 36, "CLS → LayerNorm → Dropout → Linear(64 → C) → lớp hành động", "cls", 13)
    f.text(W / 2, cy + 40, "Chi tiết từng khối: wiformer_v6_shape_branch.svg · wiformer_v6_speed_branch.svg · "
           "wiformer_v6_fusion_block3.svg", 11, "middle", fill="#777")
    f.save(os.path.join(OUT, "wiformer_v6_overview.svg"), int(cy + 60))


# =====================================================================
# 1. shape branch
# =====================================================================
def shape_branch():
    f = Fig(W, "WiFormer v6 — nhánh hình dạng (một khoảnh khắc k)",
            "Kích thước theo UT-HAR: 1 RX × 3 anten × 30 subcarrier, W = 32 mẫu.  SSHAR-ESP: xem bảng cuối hình.")
    cx, bw = [180, 450, 720], 230
    for a, c in enumerate(cx):
        x0 = c - bw / 2
        f.block(x0, 78, bw, 140, "in")
        f.text(c, 99, f"anten {a}", 14, "middle", "bold", PAL["in"][2])
        for i, (lab, k) in enumerate([("s0", 0), ("s1", 1), ("s2", 2), ("…", None), ("s29", 3)]):
            y = 112 + i * 20
            f.text(x0 + 14, y + 11, lab, 11, fill="#333")
            if k is None:
                continue
            f.rect(x0 + 40, y, 182, 15, "#fff", "#b7cbe6", rx=2, sw=0.8)
            f.wave(x0 + 44, y, 174, 15, seed=a + 2 * k, n=40, freq=0.45 + 0.13 * k)
    f.text(W / 2, 240, "Mỗi kênh (rx, anten, sub) = một đoạn W = 32 mẫu của khoảnh khắc k  →  90 đoạn", 13, "middle", fill="#333")
    for c in cx:
        f.arrow(c, 246, c, 272)

    f.block(60, 274, 780, 118, "b1", "Khối 1 — Conv1d trên từng đoạn (dùng chung trọng số cho mọi kênh)")
    f.text(78, 324, "Conv1d(1→32, k8, s2) + BN + GELU  →  Conv1d(32→64, k4, s2) + BN + GELU  →  Conv1d(64→64, k3) + BN + GELU", 12.5)
    f.text(78, 348, "AvgPool → 4 bước  →  flatten (4·64 = 256)  →  Linear(256 → 64)  →  Linear(64 → 64)", 12.5)
    f.text(78, 374, "Học dạng dao động của từng kênh trong khoảnh khắc. Kết quả: 90 token, mỗi token D = 64.", 12.5,
           fill=PAL["b1"][2], italic=True)
    for c in cx:
        f.arrow(c, 392, c, 416)

    sq, hl, tok_y = 20, 2, 422
    labs = ["s0", "s1", "s", "…", "s29"]
    starts = []
    for a, c in enumerate(cx):
        x0 = c - (len(labs) * (sq + 8) - 8) / 2
        starts.append(x0)
        for i, lab in enumerate(labs):
            x = x0 + i * (sq + 8)
            if lab == "…":
                f.text(x + sq / 2, tok_y + 15, "…", 14, "middle")
                continue
            fill = "#f5a742" if i == hl else "#9fd3a5"
            f.rect(x, tok_y, sq, sq, fill, "#555", rx=3, sw=0.8)
            f.text(x + sq / 2, tok_y + sq + 14, lab, 10.5, "middle", fill="#333")
        f.text(x0 - 8, tok_y + 15, f"t(a{a}, ·)", 11.5, "end", fill=PAL["b1"][2])

    mx, my, mw, mh = 255, 496, 390, 92
    for a, c in enumerate(cx):
        xs = starts[a] + hl * (sq + 8) + sq / 2
        f.curve(xs, tok_y + sq + 18, mx + mw / 2 + (a - 1) * 90, my - 2, "#d9822b")
    f.block(mx, my, mw, mh, "merge")
    f.text(mx + mw / 2, my + 22, "Gộp anten của cùng (RX, subcarrier s)", 14, "middle", "bold", PAL["merge"][2])
    f.text(mx + mw / 2, my + 46, "[ t(a0, s) ‖ t(a1, s) ‖ t(a2, s) ]   (3·64 = 192)", 12.5, "middle")
    f.text(mx + mw / 2, my + 68, "→ Linear(192 → 64) → token (rx, s)", 12.5, "middle")
    f.text(mx + mw / 2, my + 86, "làm cho mọi s = 0 … 29", 11, "middle", fill="#777")
    for i, s in enumerate(["Anten cách nhau vài cm", "→ cùng một góc nhìn.", "", "ESP: 1 anten / RX",
                           "→ bước này là đồng nhất."]):
        f.text(664, my + 26 + i * 15, s, 11.5, fill=PAL["merge"][2])
    f.arrow(W / 2, my + mh, W / 2, 616)

    ty = 620
    xs = f.tokens(W / 2, ty, ["CLS", "s0", "s1", "s2", "s3", "…", "s28", "s29"], "#c9b8ee", gap=10,
                  special={"CLS": ("#7b5cc4", "#fff")})
    f.text(xs[-1] + 26, ty + 16, "30 token (rx, sub) + CLS", 12, fill=PAL["b2"][2])
    f.arrow(W / 2, ty + 26, W / 2, 668)

    by, bh = 670, 254
    f.block(60, by, 780, bh, "b2", "Khối 2 — attention trên các token (rx, sub): 2 lớp Transformer, 4 head, FFN 256")
    for i, (s, wt) in enumerate([
            ("Bias cộng vào điểm attention, dùng chung cho mọi lớp:", "bold"),
            ("•  cùng RX : b_sub[h, |sᵢ − sⱼ|]  — subcarrier gần nhau thì liên quan", "normal"),
            ("•  khác RX : c_cross[h]  — một hằng số / head (chỉ khi R &gt; 1)", "normal"),
            ("•  CLS : 3 giá trị / head (CLS→token, token→CLS, CLS→CLS)", "normal"),
            ("Không có vị trí tuyệt đối → hoán vị các RX không đổi kết quả.", "normal"),
            ("CLS gom có chọn lọc theo nội dung: kênh nhạy nhận trọng số cao.", "normal")]):
        f.text(78, by + 56 + i * 24, s, 12.5, weight=wt)
    gx, gy, cs = 640, by + 54, 15
    shade = {0: "#4b2f96", 1: "#8c74d0", 2: "#cfc3ef"}
    for i in range(9):
        for j in range(9):
            fill = shade[abs(i % 3 - j % 3)] if i // 3 == j // 3 else "#e2e2e2"
            f.raw(f'<rect x="{gx + j * cs}" y="{gy + i * cs}" width="{cs}" height="{cs}" fill="{fill}" stroke="#fff" stroke-width="1"/>')
    for r in range(3):
        f.rect(gx + r * 3 * cs, gy + r * 3 * cs, 3 * cs, 3 * cs, "none", "#5b3fa6", rx=0, sw=1.4)
    f.text(gx + 4.5 * cs, gy - 8, "Bảng bias (minh hoạ 3 RX × 3 sub)", 11, "middle", fill=PAL["b2"][2])
    f.rect(gx, gy + 9 * cs + 10, 12, 12, "#8c74d0", "none", rx=0, sw=0)
    f.text(gx + 18, gy + 9 * cs + 20, "cùng RX: b_sub theo |Δs|", 11)
    f.rect(gx, gy + 9 * cs + 28, 12, 12, "#e2e2e2", "#bbb", rx=0, sw=0.6)
    f.text(gx + 18, gy + 9 * cs + 38, "khác RX: c_cross", 11)
    f.text(gx, gy + 9 * cs + 58, "UT-HAR (1 RX): chỉ có một khối chéo", 11, fill="#777")
    f.arrow(W / 2, by + bh, W / 2, by + bh + 28)

    oy = by + bh + 30
    f.pill(W / 2, oy + 20, 230, 40, "h_k = CLS đầu ra  (D = 64)", "cls", 13.5)
    f.arrow(W / 2 + 115, oy + 20, W / 2 + 160, oy + 20)
    f.text(W / 2 + 166, oy + 16, "gộp với nhánh tốc độ a_k", 12, fill="#333")
    f.text(W / 2 + 166, oy + 32, "→ Khối 3 (k = 1 … K)", 12, fill="#333")
    f.text(W / 2 - 130, oy + 16, "lặp cho mọi khoảnh khắc", 12, "end", fill="#333")
    f.text(W / 2 - 130, oy + 32, "k = 1 … K", 12, "end", fill="#333")

    end = f.table(60, oy + 70, 780, [
        ("", "UT-HAR", "SSHAR-ESP"),
        ("Bố cục R × A × S", "1 × 3 × 30", "3 × 1 × 56"),
        ("W / stride / K", "32 / 16 / 14", "64 / 32 / 30"),
        ("Đoạn vào Khối 1 mỗi khoảnh khắc", "90", "168"),
        ("Gộp anten", "Linear(192 → 64)", "đồng nhất"),
        ("Token Khối 2", "30 + CLS", "168 + CLS"),
        ("Bias khác RX (c_cross)", "không có", "có")], [80, 430, 650])
    f.save(os.path.join(OUT, "wiformer_v6_shape_branch.svg"), int(end + 14))


# =====================================================================
# 2. speed branch
# =====================================================================
def speed_branch():
    f = Fig(W, "WiFormer v6 — nhánh tốc độ (một khoảnh khắc k)",
            "Kích thước theo UT-HAR: W = 32 mẫu, fs = 125 Hz, 90 kênh.  SSHAR-ESP: xem bảng cuối hình.")
    col = PAL["speed"][1]
    # step panels
    px, py, pw, ph = [60, 335, 610], 80, 230, 170
    titles = ["① Đoạn W mẫu của một kênh", "② Trừ trung bình × cửa sổ Hann", "③ log1p|rfft|, bỏ DC"]
    for i, (x, t) in enumerate(zip(px, titles)):
        f.block(x, py, pw, ph, "speed")
        f.text(x + 14, py + 24, t, 13, weight="bold", fill=PAL["speed"][2])
    # panel 1: raw segment with its mean (dashed)
    x, y = px[0] + 16, py + 50
    f.wave(x, y - 8, 198, 70, seed=1.3, n=60, freq=0.42, color="#2c5a96")
    f.line(x, y + 27, x + 198, y + 27, "#c0392b", 1.2, "5,4")
    f.text(x + 198, y + 92, "mức trung bình của đoạn", 11, "end", fill="#c0392b")
    f.text(x, y + 110, "t = 1 … W", 11, fill="#555")
    # panel 2: hann envelope + windowed signal
    x, y = px[1] + 16, py + 50
    hann = lambda t: 0.5 - 0.5 * math.cos(2 * math.pi * t)  # noqa: E731
    f.poly([(x + j / 60 * 198, y + 27 - 33 * hann(j / 60)) for j in range(61)], "#e08a1e", 1.3, dash="5,4")
    f.poly([(x + j / 60 * 198, y + 27 + 33 * hann(j / 60)) for j in range(61)], "#e08a1e", 1.3, dash="5,4")
    f.wave(x, y - 8, 198, 70, seed=1.3, n=60, freq=0.42, color="#2c5a96", env=hann)
    f.text(x, y + 92, "Hann (chia cho trung bình = 1)", 11, fill="#9a5a0a")
    f.text(x, y + 110, "→ búp phụ −31 dB (chữ nhật: −13 dB)", 11, fill="#555")
    # panel 3: spectrum bars with DC dropped
    x, y = px[2] + 22, py + 44
    spec = [3.2] + [1.0 + 1.6 * math.exp(-((k - 4) / 2.6) ** 2) + 0.25 * math.cos(k) for k in range(1, 17)]
    f.bars(x, y, 190, 80, spec, col, drop_first=True)
    f.text(x + 6, y + 98, "DC", 10.5, "middle", fill="#c0392b")
    f.text(x + 190, y + 98, "f (Hz)", 10.5, "end", fill="#555")
    f.text(x, y + 116, "giữ W/2 = 16 bin: 3.9 … 62.5 Hz", 11, fill="#555")
    for i in range(2):
        f.arrow(px[i] + pw + 2, py + ph / 2, px[i + 1] - 4, py + ph / 2)
    f.text(W / 2, py + ph + 24, "làm cho từng kênh (rx, anten, sub) của khoảnh khắc: 90 phổ (ESP: 168)", 12.5, "middle", fill="#333")
    f.arrow(W / 2, py + ph + 32, W / 2, py + ph + 56)

    # averaging
    ay = py + ph + 58
    f.block(60, ay, 780, 200, "speed", "④ Trung bình phổ trên mọi kênh")
    sx, sy = 90, ay + 46
    for i, lab in enumerate(["kênh 1", "kênh 2", "⋮", "kênh 90"]):
        yy = sy + i * 36
        if lab == "⋮":
            f.text(sx + 116, yy + 20, "⋮", 18, "middle", "bold", "#555")
            continue
        vals = [1.0 + 1.5 * math.exp(-((k - 4 - 0.6 * i) / (2.2 + 0.4 * i)) ** 2) + 0.35 * math.cos(k * (1.3 + 0.4 * i) + i)
                for k in range(16)]
        f.bars(sx + 52, yy, 128, 26, [max(0.2, v) for v in vals], "#7fbccb", gap=1)
        f.text(sx + 44, yy + 18, lab, 11, "end", fill="#333")
    f.arrow(sx + 196, ay + 110, sx + 260, ay + 110)
    f.text(sx + 228, ay + 102, "mean", 12, "middle", "bold", PAL["speed"][2])
    mean_vals = [1.0 + 1.55 * math.exp(-((k - 4.6) / 2.6) ** 2) for k in range(16)]
    f.bars(sx + 275, ay + 50, 260, 110, mean_vals, col, gap=2)
    f.text(sx + 275, ay + 178, "3.9 Hz", 11, fill="#555")
    f.text(sx + 535, ay + 178, "62.5 Hz", 11, "end", fill="#555")
    f.text(sx + 405, ay + 178, "16 bin", 11, "middle", fill="#555")
    for i, s in enumerate(["Tốc độ thay đổi biên độ", "do chuyển động gần như", "chung cho mọi kênh",
                           "→ lấy trung bình để giảm", "nhiễu, không cần chọn kênh."]):
        f.text(658, ay + 66 + i * 19, s, 12, fill=PAL["speed"][2])
    f.arrow(W / 2, ay + 200, W / 2, ay + 226)

    # projection
    ly = ay + 228
    f.pill(W / 2 - 90, ly + 22, 210, 38, "⑤ Linear(16 → 64)", "speed", 13)
    f.arrow(W / 2 + 16, ly + 22, W / 2 + 70, ly + 22)
    f.pill(W / 2 + 170, ly + 22, 190, 38, "a_k  (D = 64)", "cls", 13.5)
    f.text(W / 2 + 270, ly + 26, "→ gộp với h_k", 12, fill="#333")

    # physics note
    ny = ly + 62
    f.rect(60, ny, 780, 74, "#fafafa", "#bbb", rx=8, sw=1)
    f.text(78, ny + 24, "Ý nghĩa: phổ biên độ ngắn hạn cho biết biên độ CSI dao động nhanh hay chậm, liên hệ với tốc độ", 12.5)
    f.text(78, ny + 44, "thay đổi độ dài đường phản xạ (mô hình CSI–tốc độ của CARM). Không phải phổ Doppler (không dùng pha).", 12.5)
    f.text(78, ny + 64, "Hann + chồng 50 %: tổng các cửa sổ là hằng số (COLA), không mẫu nào bị giảm trọng số.", 12.5, fill="#555")

    end = f.table(60, ny + 92, 780, [
        ("", "UT-HAR", "SSHAR-ESP"),
        ("W  /  fs", "32  /  125 Hz", "64  /  200 Hz"),
        ("Số bin (W/2) và bước tần số fs/W", "16 bin,  3.9 Hz", "32 bin,  3.1 Hz"),
        ("Dải tần giữ lại", "3.9 … 62.5 Hz", "3.1 … 100 Hz"),
        ("Số kênh lấy trung bình", "90 (3 anten × 30)", "168 (3 RX × 56)"),
        ("Tham số của nhánh", "16·64 + 64 = 1 088", "32·64 + 64 = 2 112")], [80, 430, 650])
    f.save(os.path.join(OUT, "wiformer_v6_speed_branch.svg"), int(end + 14))


# =====================================================================
# 3. fusion + Block 3 + classifier
# =====================================================================
def fusion_block3():
    f = Fig(W, "WiFormer v6 — gộp hai nhánh, Khối 3 và phân loại",
            "K khoảnh khắc (UT-HAR 14, SSHAR-ESP 30); hình vẽ K = 6 cho gọn")
    labels_h = ["h_1", "h_2", "h_3", "h_4", "h_5", "h_6"]
    labels_a = ["a_1", "a_2", "a_3", "a_4", "a_5", "a_6"]
    cx = 470
    f.block(60, 78, 780, 150, "note")
    f.text(78, 102, "Đầu ra hai nhánh của từng khoảnh khắc", 15, weight="bold", fill="#444")
    xs = f.tokens(cx, 118, labels_h, "#c9b8ee", w=46, gap=22)
    f.tokens(cx, 176, labels_a, "#a9dbe5", w=46, gap=22)
    f.text(xs[0] - 40, 134, "hình dạng", 12, "end", "bold", PAL["b2"][2])
    f.text(xs[0] - 40, 192, "tốc độ", 12, "end", "bold", PAL["speed"][2])
    # modality dropout marker over h row
    f.rect(xs[0] - 30, 112, xs[-1] - xs[0] + 60, 36, "none", "#c0392b", rx=6, sw=1.6, dash="6,4")
    f.text(xs[-1] + 40, 126, "× 0 khi train,", 11.5, fill="#c0392b")
    f.text(xs[-1] + 40, 141, "xác suất 0.5", 11.5, fill="#c0392b")
    f.text(xs[-1] + 40, 156, "(cả chuỗi h)", 11.5, fill="#c0392b")
    f.text(cx, 220, "Modality dropout: nhánh hình dạng lớn hơn nhiều, nên đôi khi tắt nó để Khối 3 học đọc cả nhánh tốc độ",
           11.5, "middle", fill="#555")
    for x in xs:
        f.arrow(x, 228, x, 254, "#9a5a0a", 1.3)

    # fusion
    fy = 256
    f.block(60, fy, 780, 120, "fuse", "Gộp theo khoảnh khắc (dùng chung cho mọi k)")
    f.text(cx, fy + 52, "z_k = Linear(128 → 64)( [ h_k ‖ a_k ] )", 15, "middle", "bold", PAL["fuse"][2])
    zs = f.tokens(cx, fy + 72, ["z_1", "z_2", "z_3", "z_4", "z_5", "z_6"], "#f7cf9a", w=46, gap=22)
    f.text(76, fy + 92, "Phân tích sau train: tắt một nhánh", 11, fill="#777")
    f.text(76, fy + 108, "lúc test (view_contribution.json)", 11, fill="#777")
    for x in zs:
        f.arrow(x, fy + 120, x, fy + 146, "#8d2f53", 1.3)

    # block 3
    by, bh = fy + 148, 300
    f.block(60, by, 780, bh, "b3", "Khối 3 — Transformer theo thời gian (4 head, FFN 256)")
    tx = f.tokens(330, by + 46, ["CLS", "z_1", "z_2", "z_3", "z_4", "z_5", "z_6"], "#f3c6d6", w=40, gap=10,
                  special={"CLS": ("#c2507a", "#fff")})
    for i, (s, wt) in enumerate([
            ("Số lớp = max(2, round(K/5)):  UT-HAR 3 · ESP 6", "bold"),
            ("Bias cộng vào attention, dùng chung cho mọi lớp:", "normal"),
            ("•  hai khoảnh khắc: b[h, i − j], có dấu", "normal"),
            ("   → phân biệt khoảnh khắc trước / sau", "normal"),
            ("   (2K − 1 giá trị / head: UT 27, ESP 59)", "normal"),
            ("•  CLS: 3 giá trị / head, không gắn vị trí", "normal"),
            ("CLS đọc cả chuỗi theo thứ tự → biểu diễn hành động", "normal")]):
        f.text(78, by + 104 + i * 25, s, 12.5, weight=wt)
    # signed Toeplitz matrix with CLS row/col
    K = 6
    gx, gy, cs = 560, by + 66, 22
    neg = ["#2c5a96", "#5b8bc9", "#8fb1dd", "#bcd0ec", "#dde7f5"]
    pos = ["#a8452b", "#d06a45", "#e79a7c", "#f2c2ae", "#f9e1d7"]
    for i in range(K + 1):
        for j in range(K + 1):
            if i == 0 and j == 0:
                fill = "#6d1f3e"
            elif i == 0 or j == 0:
                fill = "#c2507a" if i == 0 else "#e7a3bd"
            else:
                d = (i - 1) - (j - 1)
                fill = "#555555" if d == 0 else (pos[min(abs(d), 5) - 1] if d > 0 else neg[min(abs(d), 5) - 1])
            f.raw(f'<rect x="{gx + j * cs}" y="{gy + i * cs}" width="{cs}" height="{cs}" fill="{fill}" stroke="#fff" stroke-width="1"/>')
    f.text(gx + (K + 1) * cs / 2, gy - 10, "Bảng bias (query i, key j)", 11, "middle", fill=PAL["b3"][2])
    f.text(gx - 6, gy + cs * 0.7, "CLS", 10, "end", fill="#555")
    f.text(gx + cs / 2, gy + (K + 1) * cs + 13, "CLS", 10, "middle", fill="#555")
    lx = gx + (K + 1) * cs + 14
    for k, (c, s) in enumerate([("#a8452b", "i &gt; j: key ở trước"), ("#2c5a96", "i &lt; j: key ở sau"),
                                ("#555555", "i = j"), ("#c2507a", "bias CLS")]):
        f.rect(lx, gy + 8 + k * 22, 12, 12, c, "none", rx=0, sw=0)
        f.text(lx + 18, gy + 18 + k * 22, s, 11)
    f.arrow(330, by + bh, 330, by + bh + 26)
    f.text(342, by + bh + 18, "CLS đầu ra (64)", 11.5, fill="#555")

    # classifier
    cy = by + bh + 52
    f.pill(W / 2, cy, 600, 38, "LayerNorm → Dropout(0.1) → Linear(64 → C) → softmax", "cls", 13.5)
    f.text(W / 2, cy + 40, "C = 7 lớp (cả hai bộ dữ liệu); hàm mất mát: cross-entropy", 12, "middle", fill="#555")

    end = f.table(60, cy + 62, 780, [
        ("", "UT-HAR", "SSHAR-ESP"),
        ("Số khoảnh khắc K", "14", "30"),
        ("Gộp hai nhánh", "Linear(128 → 64)", "Linear(128 → 64)"),
        ("Số lớp Khối 3", "3", "6"),
        ("Bias Khối 3 / head", "2K − 1 = 27 (+3 CLS)", "2K − 1 = 59 (+3 CLS)"),
        ("Số lớp đầu ra C", "7", "7")], [80, 430, 650])
    f.save(os.path.join(OUT, "wiformer_v6_fusion_block3.svg"), int(end + 14))


overview()
shape_branch()
speed_branch()
fusion_block3()
print("ok")
