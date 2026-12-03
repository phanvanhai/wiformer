# WiFormer v6

Code: `models/wiformer_v6.py` (tự chứa). Chạy: `--model=wiformer_v6`; ablation: `python ablation.py --model=wiformer_v6 --list`.

## 1. Ý tưởng

Một hành động là một chuỗi các khoảnh khắc ngắn (khoảng 0.3 s), chồng nhau một nửa. Trong mỗi khoảnh khắc, mô hình xét hai khía cạnh:

- **Hình dạng chuyển động**: mỗi kênh (RX, subcarrier) thấy một dạng khác nhau. Mô hình xem từng kênh, rồi dùng attention để gộp có chọn lọc.
- **Tốc độ chuyển động**: thể hiện qua phổ biên độ ngắn hạn, gần giống nhau trên mọi kênh. Mô hình lấy trung bình phổ trên tất cả kênh.

Giữa các khoảnh khắc, mô hình đọc theo thứ tự bằng bias tương đối có dấu.

**Góc nhìn là RX.** Các anten của cùng một RX chỉ cách nhau vài cm, nên chúng có cùng góc nhìn. Với mỗi subcarrier, token của các anten được gộp thành một token. Khối 2 dùng attention giữa các token (RX, subcarrier).

## 2. Bố cục kênh

| Bộ dữ liệu | RX | Anten / RX | Subcarrier | Số token Khối 2 |
|---|---|---|---|---|
| SSHAR-ESP | 3 | 1 | 56 | 168 |
| UT-HAR | 1 | 3 | 30 | 30 |
| SSHAR-ASUS | 3 | 4 | 56 | 168 |

Khi chỉ có 1 anten mỗi RX, bước gộp anten là phép đồng nhất.

## 3. Quy tắc kích thước

Các kích thước được suy ra từ đầu vào (fs, T), không chỉnh tay cho từng bộ dữ liệu.

| Tham số | Quy tắc | SSHAR-ESP (fs 200, T 1000) | UT-HAR (fs 125, T 250) |
|---|---|---|---|
| W | bội của 16 gần nhất với 0.3·fs | 64 (0.32 s) | 32 (0.26 s) |
| Stride | W/2 | 32 | 16 |
| K | (T − W)/stride + 1 | 30 | 14 |
| Số lớp Khối 3 | max(2, round(K/5)) | 6 | 3 |
| Số lớp Khối 2 | cố định | 2 | 2 |
| D / số head / FFN | cố định | 64 / 4 / 256 | 64 / 4 / 256 |
| Conv (Khối 1) | cố định | kernel 8-4-3, flat4 | kernel 8-4-3, flat4 |

Lý do chọn W khoảng 0.3 s: bước tần số của phổ là fs/W, khoảng 3–4 Hz, đủ để tách đi và chạy, trong khi khoảnh khắc vẫn đủ ngắn để chuyển động gần như ổn định.

Lý do chọn số lớp Khối 3 khoảng K/5: chuỗi càng nhiều khoảnh khắc thì càng cần nhiều lớp để nối các pha với nhau. Trên UT-HAR, giảm từ 6 xuống 3 lớp không làm kết quả giảm.

## 4. Luồng xử lý

Hình (vẽ lại bằng `python doc/src/draw_v6_figs.py doc` và `python doc/src/draw_v6_paper_figs.py doc`):

| Hình | File |
|---|---|
| Sơ đồ luồng nhận dạng (kiểu bài báo) | [doc/wiformer_v6_flowchart.svg](doc/wiformer_v6_flowchart.svg) |
| Kiến trúc mạng dạng khối tensor, kèm phóng to Khối 2 / Khối 3 (kiểu bài báo) | [doc/wiformer_v6_network.svg](doc/wiformer_v6_network.svg) |
| Chi tiết Khối 2: lớp Transformer pre-LN, bias vị trí (kiểu bài báo) | [doc/wiformer_v6_block2.svg](doc/wiformer_v6_block2.svg) |
| Chi tiết nhánh tốc độ + phổ trung bình theo lớp (room_02) (kiểu bài báo) | [doc/wiformer_v6_speed_detail.svg](doc/wiformer_v6_speed_detail.svg) |
| Chi tiết Khối 3: lớp Transformer pre-LN, bias có dấu + bias học được, phân loại (kiểu bài báo) | [doc/wiformer_v6_block3.svg](doc/wiformer_v6_block3.svg) |
| Tổng quan | [doc/wiformer_v6_overview.svg](doc/wiformer_v6_overview.svg) |
| Nhánh hình dạng (một khoảnh khắc) | [doc/wiformer_v6_shape_branch.svg](doc/wiformer_v6_shape_branch.svg) |
| Nhánh tốc độ (một khoảnh khắc) | [doc/wiformer_v6_speed_branch.svg](doc/wiformer_v6_speed_branch.svg) |
| Gộp hai nhánh, Khối 3, phân loại | [doc/wiformer_v6_fusion_block3.svg](doc/wiformer_v6_fusion_block3.svg) |

![Sơ đồ luồng v6](doc/wiformer_v6_flowchart.svg)

![Kiến trúc mạng v6](doc/wiformer_v6_network.svg)

![Chi tiết Khối 2](doc/wiformer_v6_block2.svg)

![Chi tiết nhánh tốc độ](doc/wiformer_v6_speed_detail.svg)

![Chi tiết Khối 3](doc/wiformer_v6_block3.svg)

![Tổng quan v6](doc/wiformer_v6_overview.svg)

![Nhánh hình dạng v6](doc/wiformer_v6_shape_branch.svg)

![Nhánh tốc độ v6](doc/wiformer_v6_speed_branch.svg)

![Gộp hai nhánh, Khối 3 và phân loại v6](doc/wiformer_v6_fusion_block3.svg)

(R = số RX, A = số anten mỗi RX, S = số subcarrier, K = số khoảnh khắc, W = độ dài cửa sổ, D = 64)

| Bước | Phép tính | Kích thước |
|---|---|---|
| Chuẩn hóa (`norm=sub`, mặc định) | trừ trung bình theo thời gian của mỗi (RX, anten, subcarrier); chia một std cho mỗi (mẫu, RX) | (B, R·A, S, T) |
| Chuẩn hóa (`norm=none`) | giữ nguyên đầu vào của loader; UT-HAR + `--ut_har_norm=minmax_train` là min-max toàn cục theo tập train, giống AMCS-TCN | (B, R·A, S, T) |
| Cắt khoảnh khắc | `unfold(W, W/2)` | (B, R·A, S, K, W) |
| Khối 1 | Conv1d ×3 (BN, GELU) → flat4 → Linear → Linear(D, D), cho mỗi (RX, anten, subcarrier, khoảnh khắc) | (B, R, A, K, S, D) |
| Gộp anten | Linear(A·D → D) trên các anten của cùng (RX, subcarrier); A = 1 thì là đồng nhất | (B, R, K, S, D) |
| Khối 2 | attention trên R·S token + CLS; bias \|Δs\| khi cùng RX, c_cross khi khác RX (chỉ khi R > 1) | h: (B, K, D) |
| Nhánh tốc độ | trừ trung bình mỗi cửa sổ → Hann → log1p\|rfft\| bỏ DC → trung bình mọi kênh → Linear | a: (B, K, D) |
| Gộp hai nhánh | Linear(2D → D)([h ‖ a]); khi train, h = 0 với xác suất 0.5 (modality dropout) | (B, K, D) |
| Khối 3 | Transformer theo thời gian, bias có dấu b[i − j], CLS | (B, D) |
| Phân loại | LayerNorm → Dropout → Linear | (B, C) |

## 5. Quan hệ với v5

- Trên **SSHAR-ESP**, v6 **giống hệt v5**: cùng tham số khởi tạo và cùng đầu ra, đã kiểm tra với mọi biến thể ablation. Toàn bộ kết quả v5 chéo người và ablation trên ESP được dùng lại.
- Trên **UT-HAR**, v6 khác v5 ở hai điểm:
  - đọc dữ liệu là 1 RX × 3 anten, thay vì 3 "RX";
  - Khối 3 có 3 lớp, thay vì 6.
- Các tùy chọn thử nghiệm của v5 không đưa sang v6: `speed_level`, `k2_abs`, `spec_win=rect`.

## 6. Ablation (`ablation.py --model=wiformer_v6`)

Mỗi biến thể chỉ đổi một yếu tố so với `full`.

| Biến thể | Thay đổi |
|---|---|
| `full` | mô hình chính |
| `gate` | gộp hai nhánh bằng cổng vô hướng |
| `wo_shape` / `wo_speed` | chỉ giữ một nhánh |
| `wo_mdrop` | không dùng modality dropout |
| `shape_mean` | Khối 2 thay bằng trung bình các token |
| `k2_nobias` | Khối 2 không có bias vị trí |
| `wo_order` | Khối 3 thay bằng trung bình các khoảnh khắc |
| `sym_bias` | bias Khối 3 đối xứng b[\|i − j\|] |
| `no_overlap` / `no_win` | chỉ SSHAR: stride = W / một khoảnh khắc là cả chuỗi; Khối 3 giữ 6 lớp |
| `nonorm` | chỉ UT-HAR: min-max toàn cục theo tập train, giống AMCS-TCN |

## 7. File kết quả do `analyze` ghi

| File | Nội dung |
|---|---|
| `view_contribution.json` | chuẩn trọng số gộp của từng nhánh; test acc và recall khi tắt một nhánh lúc test |
| `gate.json` | chỉ có ở `gate`: giá trị g_k trên tập test |
| `block2_bias.json` | `b_sub[h][\|Δs\|]`, bias CLS, và `c_cross[h]` khi R > 1 |
| `block3_bias.json` | `b[h][i − j]`, bias CLS |
| `rx_permutation.json` | chỉ khi R > 1: tỉ lệ dự đoán giữ nguyên khi hoán vị vòng các RX |
