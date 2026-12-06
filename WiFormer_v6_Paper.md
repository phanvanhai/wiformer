# WiFormer v6: nhận dạng hoạt động bằng CSI WiFi như một chuỗi khoảnh khắc, mỗi khoảnh khắc có hình dạng và tốc độ

*Bản thảo nội bộ, cập nhật 2026-12-06. Quy ước: ô **[chờ]** là kết quả chưa có; câu đánh dấu *(dự kiến)* là nhận xét viết theo kết quả kỳ vọng, phải kiểm tra lại khi có số.*

*Trên SSHAR-ESP (3 RX × 1 anten), v6 trùng hoàn toàn với v5 (cùng khởi tạo, cùng đầu ra ở mọi biến thể), nên mọi kết quả SSHAR của v5 được dùng lại. Trên UT-HAR, v6 khác v5 ở cách đọc dữ liệu (1 RX × 3 anten, gộp anten) và số lớp Khối 3 (suy ra từ K).*

---

## Tóm tắt

Biên độ CSI WiFi của một hoạt động thay đổi theo thời gian, giữa các subcarrier và giữa các bộ thu (RX). WiFormer v6 coi một hoạt động là **một chuỗi các khoảnh khắc ngắn** (khoảng 0.3 s). Trong một khoảnh khắc, chuyển động gần như ổn định nên được mô tả rõ; thứ tự các khoảnh khắc mã hóa trình tự các pha của hành động. Mỗi khoảnh khắc được mô tả bằng hai thông tin bổ sung cho nhau:

- **Hình dạng chuyển động:** mỗi kênh thấy chuyển động theo một cách khác nhau. Mô hình nhìn từng kênh bằng Conv1d, gộp các anten của cùng một RX (cùng một góc nhìn), rồi gộp có chọn lọc các kênh (RX, subcarrier) bằng attention.
- **Tốc độ chuyển động:** phổ biên độ ngắn hạn (cửa sổ Hann) của từng kênh, lấy trung bình qua mọi kênh.

Hai mô tả được gộp tuyến tính theo từng khoảnh khắc, có modality dropout; một Transformer thời gian với bias tương đối **có dấu** đọc chuỗi khoảnh khắc theo thứ tự. Kích thước cửa sổ và độ sâu Khối 3 được suy ra từ tần số lấy mẫu và độ dài chuỗi, không chỉnh tay cho từng bộ dữ liệu.

**Kết quả:**
- **SSHAR-ESP, chéo người 5 fold** (10 người, 3 RX ESP32, 7 lớp): **92.90 ± 1.78 %** accuracy 6 hành động, 93.79 % macro-F1 7 lớp; hơn baseline tốt nhất (CNN-GRU, 81.81 %) 11.1 điểm và AMCS-TCN 19.1 điểm, cùng giao thức và cùng chuẩn hóa, với ít tham số nhất.
- **Chuyển phòng** (train `room_02`, test `room_01`, không train lại): 83.2 % với người và phòng đều mới, so với 64.8 % của CNN-GRU, 64.4 % của ResNet1D và 63.0 % của AMCS-TCN.
- **UT-HAR** (benchmark công khai, chia ngẫu nhiên, 5 seed): WiFormer **97.60 ± 0.28 %**, ngang AMCS-TCN (97.36 %); ResNet1D (98.56 %) và CNN-GRU (98.28 %) cao hơn khoảng 1 điểm nhưng lớn hơn WiFormer 16 và 4 lần, và chính hai mô hình này kém WiFormer 11–13 điểm khi gặp người mới.
- **Chuẩn hóa:** khi đánh giá chéo người, chuẩn hóa theo mẫu (z-score theo RX) tốt hơn min-max toàn cục ở cả bảy kiến trúc (WiFormer +3.9, các baseline +21 đến +53 điểm): mức biên độ tĩnh là "dấu vân tay" của người và vị trí, giúp khi chia ngẫu nhiên nhưng hại khi gặp người mới. WiFormer ít phụ thuộc vào cách chuẩn hóa hơn hẳn.
- **Ablation** (chéo người): mọi thành phần đều có đóng góp có ý nghĩa thống kê; thứ tự giữa các khoảnh khắc và việc chia khoảnh khắc quan trọng nhất (6–8 điểm).

---

## 1. Giới thiệu

Nhận dạng hoạt động bằng WiFi dùng thông tin trạng thái kênh (CSI) mà bộ thu đo được trên từng subcarrier. Khi người chuyển động, các đường phản xạ thay đổi nên biên độ CSI dao động. Tín hiệu có ba đặc điểm khiến bài toán khó:

1. **Mỗi kênh nhìn một phiên bản khác của cùng một chuyển động.** Dao động phụ thuộc vào vị trí RX và tần số subcarrier; một số kênh rất nhạy, một số gần như không thấy gì. Các anten của **cùng một** RX thì đặt sát nhau, nên cùng một góc nhìn.
2. **Tốc độ chuyển động là đại lượng chung.** Biên độ CSI dao động với tần số tỉ lệ với tốc độ thay đổi độ dài đường phản xạ (mô hình CSI-speed của CARM), gần như giống nhau trên mọi kênh.
3. **Hành động là một diễn biến theo thời gian.** Nhiều cặp hành động có cùng các tư thế nhưng khác trình tự (ngồi xuống / đứng lên) hoặc khác nhịp độ (ngồi xuống / ngã).

Thêm vào đó, **cách chuẩn hóa và cách chia dữ liệu quyết định kết luận.** Trên các benchmark chia ngẫu nhiên, mức biên độ tĩnh của từng kênh đủ để nhận ra tư thế, nên mô hình nào giữ được mức này đều đạt cao. Khi gặp người mới hoặc phòng mới, chính mức này lại thay đổi.

**Đóng góp:**

1. **Biểu diễn "khoảnh khắc hai nhánh" với góc nhìn là RX.** Nhánh hình dạng: Conv1d trên từng kênh, gộp anten của cùng RX, attention trên các kênh (RX, subcarrier) với bias tương đối, bất biến khi hoán vị RX. Nhánh tốc độ: phổ biên độ ngắn hạn trung bình qua mọi kênh. Kích thước suy ra từ (fs, T).
2. **Modality dropout để cân bằng hai nhánh** chênh nhau khoảng 70 lần về kích thước; gộp bằng cổng vô hướng bị "sập" về nhánh nhỏ.
3. **Transformer thời gian với bias tương đối có dấu**; bias học được nghiêng hẳn về một hướng thời gian, nhất quán trên 5 fold.
4. **Đánh giá theo ba tầng:** benchmark công khai cùng protocol với baseline (UT-HAR), chéo người 5 fold trên dữ liệu tự thu (SSHAR-ESP) kèm phân tích chuẩn hóa, và chuyển phòng. Phân tích lỗi chỉ ra lỗi chính còn lại đến từ khác biệt giữa người, và khi đổi phòng thì từ đặc trưng tốc độ bị dịch theo phòng.

## 2. Các nghiên cứu liên quan

**Nhận dạng hoạt động bằng CSI WiFi.**
- CARM (Wang et al., MobiCom 2015) liên hệ tốc độ thay đổi của CSI với tốc độ chuyển động.
- Widar3.0 (Zheng et al., MobiSys 2019) dùng phổ Doppler và đặc trưng độc lập với vị trí để tổng quát sang miền mới.
- Các mô hình học sâu (MLP, CNN, ResNet, LSTM, CNN-GRU, ViT) được tổng hợp trong SenseFi (Yang et al., Patterns 2023), cùng bộ UT-HAR (Yousefi et al., IEEE Commun. Mag. 2017).
- AMCS-TCN dùng mạng tích chập thời gian đa thang trên toàn bộ kênh.
- Đa số các mô hình này coi mọi kênh như nhau và không tách thông tin riêng của từng kênh khỏi thông tin chung.

**Transformer cho CSI.** THAT (Li et al., AAAI 2021) dùng hai luồng theo thời gian và theo kênh; các biến thể ViT chia CSI thành patch 2D với embedding vị trí tuyệt đối, không tách riêng chiều RX.

**Mã hóa vị trí tương đối.** Shaw et al. (NAACL 2018); T5 (Raffel et al., JMLR 2020) và Swin (Liu et al., ICCV 2021) dùng bias vô hướng theo khoảng cách; ALiBi (Press et al., ICLR 2022) dùng bias tuyến tính đối xứng. WiFormer dùng bias **có dấu** theo thời gian, và bias theo khoảng cách subcarrier kèm một bias chung cho cặp khác RX.

**Cửa sổ phổ.** Hann giảm rò rỉ phổ so với cửa sổ chữ nhật (Harris, Proc. IEEE 1978); với overlap 50 %, tổng các cửa sổ Hann là hằng số (COLA).

**Gộp đa nguồn và modality dropout.** ModDrop (Neverova et al., TPAMI 2016); học "tham lam" theo nguồn dễ (Wang, Tran & Feiszli, CVPR 2020); Gated Multimodal Unit (Arevalo et al., 2017).

## 3. Phương pháp

*(Các hình nằm trong `doc/`, chỉ có trên máy, không nằm trong git.)* **Hình 1** (sơ đồ luồng nhận dạng): [doc/wiformer_v6_flowchart.svg](doc/wiformer_v6_flowchart.svg). **Hình 2** (kiến trúc mạng, kèm phóng to Khối 2 và Khối 3): [doc/wiformer_v6_network.svg](doc/wiformer_v6_network.svg). **Hình 3** (chi tiết Khối 2): [doc/wiformer_v6_block2.svg](doc/wiformer_v6_block2.svg). **Hình 4** (chi tiết nhánh tốc độ, kèm phổ trung bình theo lớp trên room_02): [doc/wiformer_v6_speed_detail.svg](doc/wiformer_v6_speed_detail.svg). **Hình 5** (chi tiết Khối 3 và phân loại, kèm bias học được ở fold 0): [doc/wiformer_v6_block3.svg](doc/wiformer_v6_block3.svg). Hình tổng quan dạng sơ đồ: [doc/wiformer_v6_overview.svg](doc/wiformer_v6_overview.svg). Chi tiết từng khối: [nhánh hình dạng](doc/wiformer_v6_shape_branch.svg), [nhánh tốc độ](doc/wiformer_v6_speed_branch.svg), [gộp, Khối 3 và phân loại](doc/wiformer_v6_fusion_block3.svg).

### 3.1 Ký hiệu và tổng quan

| Ký hiệu | Ý nghĩa | SSHAR-ESP | UT-HAR |
|---|---|---|---|
| R, A | số RX, số anten mỗi RX | 3, 1 | 1, 3 |
| S | số subcarrier | 56 | 30 |
| T, fs | độ dài chuỗi, tần số lấy mẫu | 1000, 200 Hz (5 s) | 250, 125 Hz (2 s) |
| W, stride | độ dài khoảnh khắc, bước nhảy | 64 (0.32 s), 32 | 32 (0.26 s), 16 |
| K | số khoảnh khắc | 30 | 14 |
| L₃ | số lớp Khối 3 | 6 | 3 |
| D | kích thước biểu diễn | 64 | 64 |
| C | số lớp | 7 | 7 |

```
CSI (R·A·S, T)
  → chuẩn hóa theo mẫu                                   (R·A, S, T)
  → chia khoảnh khắc W, stride W/2                       (R·A, S, K, W)
  ├─ nhánh hình dạng: Conv1d mỗi (r, a, s, k) → token
  │                   → gộp anten: Linear(A·D → D)        (R, S, K, D)
  │                   → Khối 2: attention R·S token       → h_k  (K, D)
  └─ nhánh tốc độ:    Hann → log|rfft| → trung bình kênh
                      → Linear                            → a_k  (K, D)
  → gộp: z_k = Linear(2D → D)([h_k ‖ a_k])  (+ modality dropout trên h)
  → Khối 3: Transformer thời gian, bias có dấu            (D)
  → classifier                                            (C)
```

### 3.2 Chuẩn hóa theo mẫu

Với mỗi mẫu, mô hình:
1. trừ trung bình theo thời gian của từng kênh (r, a, s), bỏ mức tĩnh của kênh — phần này phụ thuộc môi trường, vị trí và người, không mang thông tin chuyển động;
2. chia cho **một** độ lệch chuẩn chung cho mỗi luồng (mẫu, RX, anten), tính trên mọi subcarrier và thời điểm.

Bước 2 cân bằng giữa các luồng RX–anten (mỗi anten có độ lợi và mức nhiễu riêng; chuẩn hóa diễn ra trước khi gộp anten) nhưng giữ độ mạnh tương đối giữa các subcarrier, vì subcarrier nào dao động mạnh hơn thì đó là subcarrier nhạy hơn. Khi mỗi RX có một anten (SSHAR-ESP), đây là một độ lệch chuẩn cho mỗi (mẫu, RX). Chuẩn hóa nằm trong mô hình và chỉ dùng thống kê của chính mẫu. Mục 5.3 so sánh cách này với min-max toàn cục.

Trên UT-HAR, để cùng protocol với AMCS-TCN, mô hình nhận đầu vào min-max toàn cục theo tập train và **bỏ** bước chuẩn hóa theo mẫu (biến thể `nonorm`).

### 3.3 Khoảnh khắc và quy tắc kích thước

Chuỗi được chia thành K khoảnh khắc dài W mẫu, chồng nhau 50 %:
- **W = bội của 16 gần nhất với 0.3·fs** (SSHAR-ESP 64, UT-HAR 32). Bước tần số của phổ là fs/W ≈ 3–4 Hz, đủ để tách đi với chạy, trong khi khoảnh khắc vẫn đủ ngắn để chuyển động gần như ổn định.
- **L₃ = max(2, round(K/5))** lớp cho Khối 3 (SSHAR-ESP 6, UT-HAR 3): chuỗi càng nhiều khoảnh khắc thì càng cần nhiều lớp để nối các pha.
- Khối 2 có 2 lớp; D = 64, 4 head, FFN 4D cho mọi bộ dữ liệu.

**Vì sao chia khoảnh khắc:**
- Một hành động là chuỗi các pha ngắn, ví dụ ngồi xuống gồm thẳng người, hạ người, ngồi yên.
- Trong khoảng 0.3 s, chuyển động gần như ổn định: hình dạng (biên độ tăng hay giảm, đột ngột hay từ từ) và tốc độ (phổ đo trong đoạn ngắn thì rõ nét, còn trên cả chuỗi thì các tốc độ bị trộn lẫn) đều được mô tả rõ.
- Đọc chuỗi khoảnh khắc theo thứ tự thì phân biệt được các hành động có cùng các pha nhưng khác trình tự hoặc nhịp độ.

Ablation xác nhận: không chia khoảnh khắc (`no_win`) mất 6.2 điểm, bỏ thứ tự (`wo_order`) mất 7.9 điểm, và lỗi ngồi ↔ đứng tăng khoảng 5 lần. Giả thuyết "kênh nhạy thay đổi theo từng khoảnh khắc" chỉ được ủng hộ yếu (mục 5.7): kênh nhạy khác nhau chủ yếu **giữa các mẫu** hơn là giữa các khoảnh khắc.

### 3.4 Nhánh hình dạng

**Token của từng kênh.** Mỗi đoạn (r, a, s, k) dài W mẫu đi qua 3 lớp Conv1d (1 → 32, k = 8, s = 2, p = 3; 32 → 64, k = 4, s = 2, p = 1; 64 → 64, k = 3, s = 1, p = 1), mỗi lớp kèm BatchNorm và GELU; AdaptiveAvgPool1d(4); Linear(256 → D) rồi Linear(D → D). Trọng số dùng chung cho mọi kênh và mọi khoảnh khắc. Vùng nhìn là 22 mẫu (0.11 s ở SSHAR-ESP). Hai lớp giảm mẫu dùng kernel là bội của stride (8 và 4 với stride 2) để mỗi mẫu đầu vào được phủ đều và độ dài giảm đúng một nửa; lớp cuối (stride 1) dùng kernel lẻ.

**Gộp anten: góc nhìn là RX.** Các anten của một RX chỉ cách nhau vài cm, nên cùng một góc nhìn. Với mỗi (r, s, k), token của A anten được ghép và chiếu `Linear(A·D → D)` thành một token. Phép chiếu có trọng số riêng cho từng anten, nên giữ được quan hệ giữa các anten (anten nào mạnh hơn, lệch pha dao động). Khi A = 1 (SSHAR-ESP), bước này là phép đồng nhất.

**Khối 2: attention trên các kênh (RX, subcarrier).** Trong mỗi khoảnh khắc, R·S token (SSHAR-ESP 168, UT-HAR 30) cùng một token CLS đi qua 2 lớp Transformer pre-norm (4 head). Bias attention học được:
- hai token cùng RX: `b_sub[h, |s − s′|]`;
- hai token khác RX (chỉ khi R > 1): hằng số `c_cross[h]`;
- CLS có 3 bias riêng.

Không có embedding vị trí tuyệt đối và không có danh tính RX, nên **đầu ra bất biến khi hoán vị RX** — hợp lý vì vị trí đặt RX thay đổi theo phòng. Đầu ra tại CLS là `h_k`.

### 3.5 Nhánh tốc độ: phổ biên độ ngắn hạn

Nhánh này **không tính Doppler** (cần pha CSI). Nó dùng phổ của chuỗi biên độ trong từng khoảnh khắc: khi độ dài đường phản xạ thay đổi, biên độ dao động với tần số tỉ lệ với tốc độ thay đổi đó (CARM), nên phổ biên độ phản ánh **tốc độ** chuyển động, không có dấu.

Với mỗi đoạn (r, a, s, k): trừ trung bình của đoạn; nhân cửa sổ Hann tuần hoàn (chia cho trung bình để hệ số khuếch đại bằng cửa sổ chữ nhật); tính `log1p|rfft|`, bỏ bin DC, còn W/2 bin (SSHAR-ESP 32 bin, 3.1–100 Hz; UT-HAR 16 bin, 3.9–62.5 Hz). Phổ được **lấy trung bình qua mọi kênh** rồi chiếu Linear(W/2 → D) thành `a_k`.

- **Lấy trung bình** vì tần số dao động do tốc độ cơ thể là chung cho mọi kênh; trung bình giảm nhiễu mà không mất thông tin tốc độ.
- **Hann:** sidelobe −31 dB so với −13 dB của cửa sổ chữ nhật; với overlap 50 %, không đoạn nào bị giảm trọng số.

Phần tính phổ không có tham số; chỉ phép chiếu Linear có 1–2K tham số.

**Phổ theo lớp trên dữ liệu thật** (Hình 4A; room_02, 10 người, tính đúng như nhánh tốc độ trước Linear): lớp tĩnh có phổ phẳng (chỉ còn nhiễu sau chuẩn hóa theo mẫu); các lớp có chuyển động dồn năng lượng về tần số thấp; chạy cao hơn đi ở 41–90 Hz và thấp hơn ở 9–38 Hz, tức phổ dịch lên khi tốc độ tăng, đúng với ý nghĩa của nhánh. Mọi lớp có một đỉnh nhỏ tại 50 Hz (có thể là nhiễu phần cứng hoặc điện lưới), không mang thông tin lớp.

### 3.6 Gộp theo khoảnh khắc và modality dropout

`z_k = Linear(2D → D)([h_k ‖ a_k])`. Gộp tuyến tính trộn **từng chiều riêng**, nên hai nhánh có thể bổ sung cho nhau ở những chiều khác nhau.

Nhánh hình dạng lớn hơn nhánh tốc độ khoảng 70 lần. **Modality dropout:** khi train, toàn bộ `h` của một mẫu bị đặt bằng 0 với xác suất 0.5, buộc Khối 3 phải đọc được nhánh tốc độ. Lúc test không dùng dropout.

### 3.7 Khối 3: Transformer thời gian với bias có dấu

Chuỗi K vector `z_k` cùng một token CLS đi qua L₃ lớp Transformer pre-norm (4 head, FFN 4D). Bias giữa khoảnh khắc i (query) và j (key) là `b[h, i − j]`, 2K − 1 giá trị mỗi head; CLS có 3 bias riêng. Vì `b[h, +d] ≠ b[h, −d]`, mỗi head có thể chuyên nhìn về quá khứ hoặc tương lai — điều kiện cần để phân biệt các hành động có cùng tư thế nhưng ngược thứ tự.

Classifier: LayerNorm, Dropout(0.1), Linear(D → C). Loss: cross-entropy.

### 3.8 Kích thước

| | SSHAR-ESP | UT-HAR |
|---|---|---|
| Tham số | 453,263 | 314,403 |
| MACs / mẫu (`thop`) | 2.38 G | 0.30 G |

`thop` không đếm FFT và phép nhân ma trận bên trong attention. Gần như toàn bộ MACs nằm ở Conv của nhánh hình dạng.

## 4. Thiết lập thí nghiệm

### 4.1 Dữ liệu

**SSHAR-ESP (dữ liệu chính), phòng `room_02`:**
- 10 người (ID 1, 2, 3, 4, 9, 10, 11, 12, 13, 14); 3 bộ thu ESP32, mỗi bộ 1 anten, 56 subcarrier;
- biên độ CSI nội suy về 200 Hz, mỗi mẫu 5 s (T = 1000);
- mỗi người 640 mẫu (80 mẫu mỗi hoạt động, 8 vị trí, nhiều hướng / lần lặp), tổng 6400 mẫu.
- **7 lớp:** ngồi xuống, đứng lên, cúi nhặt, ngã, đi, chạy, và **tĩnh** (gộp "nằm im" và "phòng trống": không có chuyển động nên gần như không phân biệt được bằng biên độ CSI, và trong ứng dụng đều là "không có hoạt động"). Lớp tĩnh có 160 mẫu mỗi người.
- `room_01` (10 người, RX đặt ở vị trí khác) chỉ dùng cho thí nghiệm chuyển phòng.

**UT-HAR (benchmark công khai):** 1 RX Intel 5300 × 3 anten × 30 subcarrier, T = 250 (2 s, lấy mẫu lại 125 Hz), 7 lớp (nằm, ngã, đi, cúi, chạy, ngồi, đứng). Split có sẵn của SenseFi: 3977 train / 496 val / 500 test, chia **ngẫu nhiên theo mẫu**.

### 4.2 Giao thức đánh giá

**SSHAR-ESP, chéo người 5 fold (giao thức chính).** 10 người ghép thành 5 cặp: (13, 14), (2, 10), (3, 11), (1, 9), (4, 12). Ở fold f, test là cặp f, val là cặp (f + 1) mod 5, 6 người còn lại để train (3840 / 1280 / 1280). Mỗi người ở tập test đúng một lần; không người nào vừa ở train vừa ở test.

**SSHAR-ESP, chuyển phòng.** Mô hình của 5 fold (train ở `room_02`) được chạy trên toàn bộ `room_01`, không train lại (mục 5.8).

**UT-HAR, cùng protocol với AMCS-TCN.** Cùng split, cùng đầu vào (min-max toàn cục theo tập train), cùng class weight của AMCS-TCN `[1, 1, 0.8, 1, 0.8, 1.5, 2]`, cùng 5 seed (42, 3407, 1024, 2024, 0), cùng thước đo. Vì chia ngẫu nhiên nên cùng người và cùng bản ghi có thể nằm ở cả train và test: UT-HAR đo khả năng **khớp dữ liệu**, không đo khả năng tổng quát sang người mới. Mục đích là kiểm tra mô hình không thua xa các mô hình mạnh trên benchmark chuẩn. Các baseline khác (mục 4.5) cũng chạy đúng protocol này.

### 4.3 Thước đo

- **SSHAR-ESP, chính: accuracy trên 6 hành động** (chỉ tính mẫu có nhãn thật là hành động; đoán thành "tĩnh" vẫn tính sai). Sáu lớp hành động cân bằng tuyệt đối nên đây là balanced accuracy 6 lớp. Không dùng accuracy 7 lớp làm thước đo chính vì lớp tĩnh (25 % tập test, gần như luôn đúng) thu hẹp khoảng cách giữa các mô hình.
- **Phụ:** macro-F1 7 lớp, accuracy 7 lớp.
- **Kiểm định trên SSHAR-ESP: McNemar gộp 5 fold** (số mẫu hành động chỉ A đúng và chỉ B đúng, kiểm định nhị thức chính xác).
- **UT-HAR:** accuracy và macro-F1, trung bình ± độ lệch chuẩn qua 5 seed (ddof = 0).

### 4.4 Huấn luyện

Giao thức dữ liệu và đánh giá giống nhau cho mọi mô hình. AMCS-TCN giữ công thức huấn luyện của code gốc; các baseline còn lại (CNN-GRU, ResNet1D, BiMamba, ViT, THAT) dùng đúng công thức của WiFormer, nên khác biệt chỉ còn ở kiến trúc.

| | WiFormer và CNN-GRU, ResNet1D, BiMamba, ViT, THAT | AMCS-TCN |
|---|---|---|
| Optimizer | Adam, lr 1e-3 | Adam, lr 1e-3 |
| Lịch lr | warmup 5 epoch + cosine về 0 ở epoch 100 | StepLR(20, 0.5) |
| Batch | 32 | 64 (UT-HAR), 32 (SSHAR-ESP) |
| Dừng sớm | không (đủ 100 epoch) | patience 10 (UT-HAR); không (SSHAR-ESP) |
| Checkpoint | val accuracy cao nhất | val accuracy cao nhất |
| Khác | dropout 0.1 (WiFormer) | nhiễu Gaussian 0.02 khi train (như code gốc) |

SSHAR-ESP: 1 seed (42) mỗi fold, không class weight. UT-HAR: 5 seed, class weight `[1, 1, 0.8, 1, 0.8, 1.5, 2]` cho mọi mô hình. Phần cứng: Kaggle T4 / P100; một run SSHAR của WiFormer khoảng 3 h, một seed UT-HAR khoảng 40 phút.

Con số trong bài gốc của các baseline không được đưa vào bảng so sánh vì khác giao thức (cách chia dữ liệu, chuẩn hóa, cách chọn checkpoint).

### 4.5 Baseline

- **AMCS-TCN** (cài lại sát code gốc, chi tiết: `amsc-tcn/code/docs/AMCS_TCN_report.md`).
- **CNN-GRU** (SenseFi): Conv2d trên lưới (luồng × subcarrier) theo thời gian, rồi GRU.
- **ResNet1D:** ResNet-18 với Conv1d theo thời gian, mỗi kênh (luồng, subcarrier) là một kênh vào.
- **BiMamba** (Bidirectional Mamba cho WiFi HAR, code KUSTTHY): Conv1d tách theo nhóm, rồi các cặp lớp Mamba quét xuôi và ngược. Kích thước như code gốc cho UT-HAR (8 lớp); trên SSHAR-ESP 2 lớp, chuỗi pool từ 1000 về 250 bước. Bản cài đặt dùng thư viện mamba_ssm chuẩn, nên mỗi lớp Mamba quét một chiều (code gốc dùng biến thể `bimamba_type="v1"` của Vision Mamba, quét hai chiều trong mỗi lớp).
- **ViT** (SenseFi): ma trận CSI (thời gian × kênh) chia thành patch như một ảnh; patch 50 bước × 18 kênh trên UT-HAR (như SenseFi), 50 bước × 14 kênh trên SSHAR-ESP (14 chia hết 56 subcarrier của một RX); 1 khối Transformer, 5 head.
- **THAT** (Li và cộng sự, AAAI 2021): hai luồng Transformer, luồng thời gian (mã hóa vị trí Gaussian, FFN là CNN đa tỉ lệ) và luồng kênh (mỗi subcarrier là một token), rồi Conv và max pool. Cài lại theo code gốc, đã kiểm tra cho đầu ra trùng code gốc với cùng trọng số; kích thước theo từng bộ dữ liệu (khoảng 10 chiều mỗi head như bản gốc).

Đầu vào của baseline: 3 luồng × subcarrier (SSHAR-ESP: 3 RX × 56; UT-HAR: 3 anten × 30) xếp thành kênh, với hai cách chuẩn hóa như WiFormer (mục 5.3): z-score theo mẫu (cùng công thức với WiFormer) và min-max toàn cục theo tập train.

### 4.6 Các biến thể ablation

Mỗi biến thể đổi **một** điểm so với `full`; chạy trên SSHAR-ESP chéo người, z-score theo RX.

| Nhóm | Biến thể | Thay đổi | Câu hỏi |
|---|---|---|---|
| D. Khoảnh khắc và thứ tự | `no_win` | W = T (K = 1) | Có cần chia khoảnh khắc? |
| | `no_overlap` | stride = W (K = 15) | Có cần overlap 50 %? |
| | `wo_order` | Khối 3 = trung bình các khoảnh khắc | Có cần thứ tự? |
| | `sym_bias` | bias Khối 3 đối xứng `b[\|i − j\|]` | Có cần hướng trước / sau? |
| C. Gộp kênh có chọn lọc | `shape_mean` | Khối 2 = trung bình các token | Attention có hơn trung bình? |
| A. Hai khía cạnh | `wo_shape` | chỉ nhánh tốc độ | Có cần nhánh hình dạng? |
| | `wo_speed` | chỉ nhánh hình dạng | Có cần nhánh tốc độ? |
| B. Cách gộp | `gate` | cổng vô hướng `z = g·LN(h) + (1 − g)·LN(a)` | Gộp tuyến tính hay cổng? |
| | `wo_mdrop` | không modality dropout | Có cần dropout? |
| E. Góc nhìn là RX (UT-HAR) | 3 anten = 3 góc nhìn | bỏ gộp anten, attention trên 90 token | Có cần gộp anten? |

Trong `no_win` và `no_overlap`, Khối 3 giữ 6 lớp để chỉ cách chia khoảnh khắc thay đổi.

## 5. Kết quả

### 5.1 Kết quả chính: SSHAR-ESP, chéo người 5 fold

| Fold (cặp test) | 6 hành động | 7 lớp | Epoch tốt nhất | Val acc |
|---|---|---|---|---|
| 0 (13, 14) | 91.67 | 93.75 | 51 | 93.1 |
| 1 (2, 10) | 91.15 | 93.36 | 71 | 97.1 |
| 2 (3, 11) | 92.81 | 94.61 | 28 | 98.4 |
| 3 (1, 9) | 93.12 | 94.84 | 55 | 96.0 |
| 4 (4, 12) | 95.73 | 96.72 | 49 | 92.7 |
| **Trung bình** | **92.90 ± 1.78** | **94.66 ± 1.30** | | |

**So sánh với baseline** (cùng giao thức; mỗi mô hình với chuẩn hóa tốt nhất của nó; p là McNemar gộp 4800 mẫu hành động so với WiFormer):

| Mô hình | Chuẩn hóa | 6 hành động | 7 lớp | Macro-F1 7 lớp | p | Params | MACs |
|---|---|---|---|---|---|---|---|
| **WiFormer v6** | z-score theo RX | **92.90 ± 1.78** | **94.66 ± 1.30** | **93.79 ± 1.59** | | 453K | 2.38 G |
| CNN-GRU | z-score theo RX | 81.81 ± 2.91 | 86.31 ± 2.21 | 84.08 ± 2.56 | 5.8e-82 | 2.00 M | 6.71 G |
| ResNet1D | z-score theo RX | 80.19 ± 7.06 | 84.86 ± 5.65 | 82.15 ± 6.96 | 2.1e-100 | 5.19 M | 0.29 G |
| ViT | z-score theo RX | 78.98 ± 4.12 | 84.02 ± 3.37 | 81.59 ± 3.87 | 4.9e-113 | 6.56 M | 1.54 G |
| THAT | z-score theo RX | 75.31 ± 5.59 | 81.44 ± 4.19 | 78.52 ± 4.70 | 2.1e-143 | 15.0 M | 1.37 G |
| AMCS-TCN | z-score theo RX | 73.83 ± 5.49 | 80.27 ± 4.23 | 77.23 ± 4.93 | 8.4e-177 | 1.42 M | 0.50 G |
| BiMamba | z-score theo RX | 71.33 ± 4.16 | 78.48 ± 3.13 | 75.06 ± 3.62 | 4.5e-196 | 653K | 0.10 G |

Với mọi baseline, z-score theo mẫu tốt hơn min-max toàn cục (mục 5.3), nên bảng dùng z-score.

Accuracy 6 hành động theo fold:

| Mô hình | F0 | F1 | F2 | F3 | F4 |
|---|---|---|---|---|---|
| WiFormer v6 | 91.67 | 91.15 | 92.81 | 93.12 | 95.73 |
| AMCS-TCN (z-score theo RX) | 70.31 | 72.92 | 76.77 | 81.56 | 67.60 |
| Chênh lệch | +21.4 | +18.2 | +16.0 | +11.6 | +28.1 |

**Nhận xét:**
- **Cùng chuẩn hóa và cùng công thức huấn luyện, chỉ khác kiến trúc**, WiFormer hơn baseline tốt nhất (CNN-GRU) **11.1 điểm** và AMCS-TCN **19.1 điểm**; mọi chênh lệch đều có ý nghĩa thống kê (p < 1e-80). Số mẫu chỉ WiFormer đúng / chỉ baseline đúng: 681 / 149 với CNN-GRU, 754 / 144 với ResNet1D.
- WiFormer cũng ổn định nhất giữa các người: độ lệch chuẩn giữa các fold 1.78, so với 2.91–7.06 của các baseline.
- WiFormer ít tham số nhất (453K): ít hơn CNN-GRU 4.4 lần, ResNet1D 11 lần, THAT 33 lần. Mô hình lớn hơn không tổng quát tốt hơn sang người mới: THAT (15 M) kém CNN-GRU (2 M) 6.5 điểm.
- **Khoảng cách lớn nhất nằm ở các hành động tại chỗ** (recall AMCS-TCN → WiFormer): ngồi 63.7 → 91.6, đứng 61.0 → 95.1, cúi 80.8 → 98.6, ngã 84.0 → 97.6, đi 82.4 → 98.2, chạy 71.1 → 76.1, tĩnh 99.6 → 99.9.
- Lớp chạy chỉ tăng 5 điểm: với người 10, cả hai mô hình chỉ nhận đúng 8.8 % mẫu chạy, và 71 % số mẫu chạy WiFormer sai thì AMCS-TCN cũng sai — bằng chứng độc lập rằng lỗi chạy → đi đến từ dữ liệu (mục 5.6).
- **Chi phí:** so với AMCS-TCN, WiFormer ít tham số hơn khoảng 3 lần nhưng nhiều MACs hơn khoảng 4.8 lần (Conv chạy trên từng kênh và khoảnh khắc); CNN-GRU tốn MACs nhất (6.71 G). Độ trễ CPU, batch 1: WiFormer ~250 ms, AMCS-TCN ~286 ms.

### 5.2 Benchmark công khai: UT-HAR, cùng protocol cho mọi mô hình

Cùng split SenseFi, cùng đầu vào min-max toàn cục theo tập train, cùng class weight, cùng 5 seed.

| Seed | 42 | 3407 | 1024 | 2024 | 0 | Trung bình | Macro-F1 | Params | MACs / mẫu |
|---|---|---|---|---|---|---|---|---|---|
| ResNet1D | 98.60 | 98.60 | 98.40 | 98.80 | 98.40 | **98.56 ± 0.15** | **97.78 ± 0.23** | 5.12 M | 0.07 G |
| CNN-GRU | 98.40 | 98.40 | 98.20 | 98.40 | 98.00 | 98.28 ± 0.16 | 97.52 ± 0.20 | 1.31 M | 0.90 G |
| **WiFormer v6** | 97.40 | 97.80 | 97.20 | 97.60 | 98.00 | 97.60 ± 0.28 | 96.49 ± 0.50 | **314K** | 0.30 G |
| WiFormer v6, không class weight | 98.20 | 96.40 | 97.20 | 98.20 | 97.60 | 97.52 ± 0.68 | 96.28 ± 1.07 | 314K | 0.30 G |
| AMCS-TCN | 97.20 | 97.20 | 98.00 | 97.00 | 97.40 | 97.36 ± 0.34 | 95.88 ± 0.41 | 487K | 0.07 G |
| THAT | 98.00 | 95.40 | 97.20 | 97.20 | 98.20 | 97.20 ± 0.99 | 96.02 ± 1.31 | 1.89 M | 0.28 G |
| ViT | 94.80 | 95.60 | 94.80 | 94.80 | 94.20 | 94.84 ± 0.45 | 93.38 ± 0.73 | 10.6 M | 0.28 G |
| BiMamba | 95.60 | 96.80 | 97.00 | 85.80 | 96.40 | 94.32 ± 4.29 | 92.82 ± 4.49 | 596K | 0.11 G |

BiMamba, seed 2024: huấn luyện phân kỳ ở epoch 19 (accuracy train rơi về khoảng 30 % và không hồi lại), checkpoint tốt nhất là epoch 18; bốn seed còn lại trung bình 96.45 %.

Bài gốc của AMCS-TCN báo 98.72 % trên dataset riêng 10 lớp, chia ngẫu nhiên 80/20; bài gốc của BiMamba báo khoảng 99 % trên UT-HAR với tập val và test gộp làm một, dùng cả để theo dõi huấn luyện lẫn để báo cáo. Vì khác giao thức nên không so trực tiếp được. Chạy lại BiMamba theo đúng giao thức của code gốc (dùng nguyên các file đọc dữ liệu và huấn luyện của code gốc: `reshape(N, 90, 250)`, min-max riêng cho từng file, val = test = X_val + X_test, batch 128, không scheduler, không class weight, báo cáo mô hình ở epoch cuối; 1 seed), BiMamba đạt 97.73 % ở epoch cuối, cũng là mức cao nhất trong 100 epoch, và không epoch nào đạt 98 %. Giao thức gốc vì vậy cho cao hơn giao thức của chúng tôi khoảng 2 điểm (95.60 % cùng seed), nhưng không giải thích hết con số 99 %; phần còn lại có thể đến từ lớp Mamba quét hai chiều của bản gốc (mục 4.5).

**Nhận xét:**
- **Trên split ngẫu nhiên, các mô hình mạnh đều nằm trong khoảng 1.4 điểm** (97.2–98.6 %). ResNet1D và CNN-GRU cao hơn WiFormer 0.96 và 0.68 điểm (Welch t-test p ≈ 0.001 và 0.005), nhưng lớn hơn WiFormer 16 và 4 lần về tham số.
- **Thứ hạng đảo ngược khi gặp người mới:** trên SSHAR-ESP chéo người, chính ResNet1D và CNN-GRU kém WiFormer 12.7 và 11.1 điểm (mục 5.1), và kém 18–19 điểm khi đổi phòng (mục 5.8). Mô hình lớn khớp tốt split ngẫu nhiên, nơi cùng người và cùng bản ghi có ở cả train lẫn test, nhưng không tổng quát sang người mới.
- So với AMCS-TCN, WiFormer v6 **ngang và nhỉnh hơn**: accuracy 97.60 ± 0.28 so với 97.36 ± 0.34, macro-F1 96.49 ± 0.50 so với 95.88 ± 0.41, cao hơn ở 4/5 seed, với ít hơn 1/3 tham số. Chênh lệch chưa có ý nghĩa thống kê (Welch t-test: accuracy p ≈ 0.3, macro-F1 p ≈ 0.1), nên kết luận đúng là "ngang".
- Class weight gần như không đổi kết quả của WiFormer (97.60 so với 97.52 khi không dùng) nhưng làm dao động giữa các seed nhỏ hơn (0.28 so với 0.68).
- Recall theo lớp (có class weight, trung bình 5 seed): nằm 95.2, ngã 99.2, đi 99.0, cúi 97.2, chạy 99.6, ngồi 92.6, đứng 93.8. Các lớp khó nhất là các tư thế tĩnh gần nhau (ngồi, đứng, nằm).
- Với đầu vào min-max, nhánh hình dạng một mình đạt 97.5 %, nhánh tốc độ một mình khoảng 68.8 %: trên split ngẫu nhiên, mức biên độ của từng kênh (giữ lại bởi min-max) gần như đủ để phân loại.
- Điểm quan trọng là **cách đọc dữ liệu đúng phần cứng**: coi 3 anten của một RX là 3 góc nhìn (như v5) chỉ đạt 95.16 ± 0.62 (mục 5.4, nhóm E).

### 5.3 Chuẩn hóa: min-max toàn cục hay z-score theo mẫu?

Hai cách chuẩn hóa được thử trên **mọi** kiến trúc và **cả hai** giao thức (chéo người và chia ngẫu nhiên), để biết kết luận thuộc về giao thức hay về riêng một mô hình. Z-score: trừ trung bình theo thời gian của từng kênh, chia một độ lệch chuẩn cho mỗi luồng (mẫu, RX, anten); trên SSHAR-ESP luồng chính là RX, trên UT-HAR là từng anten. Mọi mô hình dùng cùng định nghĩa này.

| Mô hình | Chuẩn hóa | SSHAR-ESP chéo người: 6 hành động | SSHAR-ESP: Macro-F1 7 lớp | UT-HAR: Accuracy | UT-HAR: Macro-F1 |
|---|---|---|---|---|---|
| AMCS-TCN | Min-max toàn cục (giữ mức biên độ tĩnh) | 52.67 ± 5.52 | 55.13 ± 7.34 | 97.36 ± 0.34 | 95.88 ± 0.41 |
| AMCS-TCN | Z-score theo (luồng, subcarrier) | 70.27 ± 2.34 | 74.12 ± 2.15 | – | – |
| AMCS-TCN | Z-score theo luồng (bỏ mức biên độ tĩnh) | 73.83 ± 5.49 | 77.23 ± 4.93 | 73.60 ± 0.85 | 64.57 ± 1.00 |
| WiFormer v6 | Min-max toàn cục | 89.02 ± 5.22 | 90.53 ± 4.26 | **97.60 ± 0.28** | **96.49 ± 0.50** |
| WiFormer v6 | Z-score theo luồng | **92.90 ± 1.78** | **93.79 ± 1.59** | 89.20 ± 0.75 | 84.34 ± 1.26 |
| CNN-GRU | Min-max toàn cục | 45.75 ± 8.33 | 48.96 ± 9.56 | 98.28 ± 0.16 | 97.52 ± 0.20 |
| CNN-GRU | Z-score theo luồng | 81.81 ± 2.91 | 84.08 ± 2.56 | 92.16 ± 0.20 | 88.61 ± 0.35 |
| ResNet1D | Min-max toàn cục | 57.94 ± 9.92 | 59.92 ± 9.24 | 98.56 ± 0.15 | 97.78 ± 0.23 |
| ResNet1D | Z-score theo luồng | 80.19 ± 7.06 | 82.15 ± 6.96 | 90.80 ± 1.17 | 86.43 ± 1.52 |
| BiMamba | Min-max toàn cục | 44.10 ± 11.56 | 49.59 ± 11.22 | 94.32 ± 4.29 | 92.82 ± 4.49 |
| BiMamba | Z-score theo luồng | 71.33 ± 4.16 | 75.06 ± 3.62 | 85.00 ± 1.98 | 78.86 ± 2.17 |
| ViT | Min-max toàn cục | 26.10 ± 18.05 | 27.38 ± 15.35 | 94.84 ± 0.45 | 93.38 ± 0.73 |
| ViT | Z-score theo luồng | 78.98 ± 4.12 | 81.59 ± 3.87 | 84.60 ± 1.00 | 81.24 ± 1.20 |
| THAT | Min-max toàn cục | 45.27 ± 10.62 | 49.02 ± 10.84 | 97.20 ± 0.99 | 96.02 ± 1.31 |
| THAT | Z-score theo luồng | 75.31 ± 5.59 | 78.52 ± 4.70 | 89.72 ± 0.61 | 84.45 ± 0.65 |

SSHAR-ESP: 5 fold, không class weight. UT-HAR: 5 seed, mọi ô dùng class weight `[1, 1, 0.8, 1, 0.8, 1.5, 2]`.

WiFormer theo fold (F0 – F4):

| Chuẩn hóa | F0 | F1 | F2 | F3 | F4 | Macro-F1 7 lớp |
|---|---|---|---|---|---|---|
| Min-max toàn cục | 80.31 | 89.17 | 91.88 | 93.96 | 89.79 | 90.53 ± 4.26 |
| Z-score theo RX | 91.67 | 91.15 | 92.81 | 93.12 | 95.73 | 93.79 ± 1.59 |

**Nhận xét:**
- **Với AMCS-TCN, z-score theo mẫu hơn min-max 21.2 điểm.** Min-max giữ mức biên độ tuyệt đối của từng kênh — "dấu vân tay" của người và vị trí — nên không tổng quát sang người mới.
- **Các baseline khác cho cùng kết luận, còn mạnh hơn:** chuyển từ z-score sang min-max, ViT giảm 52.9 điểm, CNN-GRU 36.1, THAT 30.0, BiMamba 27.2, ResNet1D 22.3; với min-max, các baseline chỉ còn 26–58 %. ViT (6.6 M tham số) sụp mạnh nhất, fold 0 chỉ còn 21 %: mô hình càng lớn càng dễ học thuộc mức biên độ tĩnh của người train.
- **Với WiFormer, z-score cũng tốt hơn, nhưng mức chênh nhỏ hơn nhiều: 3.9 điểm** (92.90 so với 89.02; 322 mẫu hành động chỉ z-score đúng, 136 chỉ min-max đúng, McNemar p ≈ 2e-18). Ưu thế của chuẩn hóa theo mẫu vì vậy là thuộc tính của giao thức chéo người, đúng ở cả bảy kiến trúc; đồng thời WiFormer ít phụ thuộc vào cách chuẩn hóa hơn hẳn (−3.9 so với −21 đến −53 điểm). Với min-max, WiFormer (89.0 %) hơn baseline tốt nhất (ResNet1D, 57.9 %) 31 điểm.
- **Min-max làm kết quả kém ổn định giữa các người:** độ lệch chuẩn giữa các fold tăng từ 1.78 lên 5.22. Mức giảm tập trung ở fold 0 (−11.4) và fold 4 (−5.9), còn fold 1–3 gần như không đổi: mức biên độ tĩnh chỉ hại khi người test khác xa người train.
- Recall giảm ở các hành động tại chỗ (ngồi 91.6 → 86.2, đứng 95.1 → 87.4, ngã 97.6 → 92.8) và ở lớp đi (98.2 → 93.8); lớp chạy gần như không đổi (76.1 → 77.1).
- Một lý do WiFormer ít bị ảnh hưởng: nhánh tốc độ trừ trung bình của từng khoảnh khắc trước khi tính phổ, nên không thấy mức biên độ tĩnh; với min-max, chỉ nhánh tốc độ vẫn đạt trung bình 88.8 % (7 lớp).
- Bằng chứng bổ sung: thêm trực tiếp mức biên độ của từng kênh vào WiFormer (biến thể `full_level`, fold 0) làm accuracy giảm từ 91.67 xuống 73.75.
- Chia **một** độ lệch chuẩn cho mỗi luồng RX–anten tốt hơn chia riêng từng subcarrier (+3.6 điểm với AMCS-TCN, p ≈ 5e-7): độ mạnh tương đối giữa các subcarrier có ích.
- **Đối chiếu với UT-HAR:** trên split ngẫu nhiên, chính mức biên độ tĩnh lại là thông tin mạnh nhất: bỏ nó (z-score) làm mọi mô hình giảm, AMCS-TCN 23.8 điểm, ViT 10.2, BiMamba 9.3, WiFormer 8.4, ResNet1D 7.8, THAT 7.5, CNN-GRU 6.1. Khi người test đã có trong tập train, mức biên độ tĩnh là lối tắt nhận người và vị trí. Với z-score, WiFormer hơn AMCS-TCN 15.6 điểm, ViT 4.6 và BiMamba 4.2 điểm, ngang THAT (−0.5), kém CNN-GRU 3.0 và ResNet1D 1.6 điểm. Hai giao thức cho kết luận ngược nhau về chuẩn hóa; vì vậy chúng tôi dùng min-max cho UT-HAR (để cùng protocol với baseline) và z-score theo RX cho mọi thí nghiệm chéo người, kể cả ablation.

### 5.4 Ablation

Mọi biến thể đủ 5 fold (4800 mẫu hành động). Δ: chênh lệch accuracy 6 hành động so với `full`. Lỗi tại chỗ / di chuyển: số mẫu bị đoán nhầm **trong cùng nhóm** (ngồi / đứng / cúi / ngã; đi / chạy). "full đúng / B đúng": số mẫu chỉ `full` đúng và chỉ biến thể B đúng. p: McNemar gộp 5 fold.

**Bảng 1. Ablation trên SSHAR-ESP, chéo người, 5 fold.**

| Nhóm | Biến thể | F0 | F1 | F2 | F3 | F4 | 6 hành động | Macro-F1 | Δ | Lỗi tại chỗ | Lỗi di chuyển | full đúng / B đúng | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | **full** | 91.67 | 91.15 | 92.81 | 93.12 | 95.73 | **92.90 ± 1.78** | **93.81** | | **134** | 180 | | |
| D | no_win | 86.46 | 83.23 | 86.88 | 90.94 | 85.94 | 86.69 ± 2.77 | 88.54 | −6.21 | 445 | 187 | 458 / 160 | < 1e-4 |
| D | no_overlap | 86.77 | 89.90 | 91.98 | 92.40 | 94.79 | 91.17 ± 3.01 | 92.34 | −1.73 | 212 | 206 | 197 / 114 | < 1e-4 |
| D | wo_order | 85.42 | 81.88 | 85.62 | 87.40 | 84.79 | 85.02 ± 2.01 | 86.93 | −7.88 | 499 | 210 | 486 / 108 | < 1e-4 |
| D | sym_bias | 86.15 | 90.83 | 92.29 | 92.60 | 91.77 | 90.73 ± 2.65 | 91.93 | −2.17 | 239 | 172 | 206 / 102 | < 1e-4 |
| C | shape_mean | 84.58 | 91.25 | 91.56 | 87.29 | 93.12 | 89.56 ± 3.52 | 90.96 | −3.33 | 275 | 205 | 267 / 107 | < 1e-4 |
| A | wo_shape | 84.38 | 90.73 | 89.90 | 86.67 | 93.23 | 88.98 ± 3.48 | 90.43 | −3.92 | 267 | 253 | 292 / 104 | < 1e-4 |
| A | wo_speed | 85.62 | 89.48 | 92.92 | 93.54 | 93.65 | 91.04 ± 3.48 | 92.29 | −1.85 | 187 | 235 | 222 / 133 | < 1e-4 |
| B | gate | 87.19 | 92.19 | 92.08 | 90.31 | 89.48 | 90.25 ± 2.07 | 91.55 | −2.65 | 265 | 200 | 250 / 123 | < 1e-4 |
| B | wo_mdrop | 87.92 | 88.33 | 92.19 | 92.40 | 93.85 | 90.94 ± 2.65 | 92.19 | −1.96 | 233 | 198 | 221 / 127 | < 1e-4 |

**Bảng 2. Lỗi theo cặp lớp, cộng 5 fold.**

| Biến thể | ngồi ↔ đứng | ngã ↔ ngồi | đi ↔ chạy | cúi ↔ đứng | Tổng lỗi hành động |
|---|---|---|---|---|---|
| **full** | **55** | **37** | 180 | **28** | **341** |
| no_win | 258 | 102 | 187 | 75 | 639 |
| no_overlap | 109 | 50 | 206 | 42 | 424 |
| wo_order | 291 | 91 | 210 | 86 | 719 |
| sym_bias | 95 | 81 | **172** | 44 | 445 |
| shape_mean | 85 | 115 | 205 | 59 | 501 |
| wo_shape | 105 | 72 | 253 | 54 | 529 |
| wo_speed | 86 | 59 | 235 | 29 | 430 |
| gate | 81 | 75 | 200 | 78 | 468 |
| wo_mdrop | 94 | 81 | 198 | 44 | 435 |

**Bảng 3. Nhóm E: góc nhìn là RX (UT-HAR, cùng protocol, 5 seed).**

| Cách đọc UT-HAR | Khối 2 | Khối 3 | Accuracy | Macro-F1 |
|---|---|---|---|---|
| 3 anten = 3 góc nhìn (không gộp anten) | 90 token | 6 lớp | 95.16 ± 0.62 | 92.86 |
| 3 anten = 3 góc nhìn (không gộp anten) | 90 token | 3 lớp | 95.04 ± 0.77 | 92.53 |
| **1 RX × 3 anten, gộp anten (v6)** | 30 token | 3 lớp | **97.52 ± 0.68** | **96.28** |

Cả ba dòng đều không dùng class weight. Đổi Khối 3 từ 6 xuống 3 lớp gần như không đổi kết quả (95.16 → 95.04), nên mức tăng **2.5 điểm** (95.04 → 97.52, macro-F1 +3.8) đến từ việc gộp anten. Lợi ích nằm ở các tư thế tĩnh: recall trung bình nằm 89.0 → 94.6, ngồi 83.0 → 91.4, đứng 87.2 → 93.2.

**Nhận xét:**

1. **Mọi thành phần đều có đóng góp có ý nghĩa thống kê** (p < 1e-4 với mọi biến thể trên SSHAR-ESP).
2. **Khoảnh khắc và thứ tự (nhóm D) quan trọng nhất.** `wo_order` mất 7.9 điểm, `no_win` 6.2 điểm, lỗi tại chỗ tăng 3.7 và 3.3 lần; lỗi ngồi ↔ đứng tăng từ 55 lên 291 và 258. Bỏ overlap (−1.73) làm lỗi ngồi ↔ đứng tăng gấp đôi. Bias đối xứng (−2.17) làm tăng nhầm "hạ người từ từ" với "hạ người đột ngột" (ngã ↔ ngồi 81 so với 37).
3. **Gộp kênh có chọn lọc (nhóm C)** sửa nhầm ngã ↔ ngồi: `shape_mean` có 115 lỗi, cao nhất trong mọi biến thể. Trên UT-HAR, thay attention bằng trung bình còn làm giảm 5.6 điểm (95.6 → 90.0, 1 seed): chọn kênh nhạy quan trọng ở cả hai bộ dữ liệu.
4. **Hai khía cạnh (nhóm A) bổ sung cho nhau:** nhánh tốc độ cho đi ↔ chạy (`wo_speed`: 235 so với 180), nhánh hình dạng là nền tảng chung (`wo_shape` kém ở cả hai nhóm lỗi).
5. **Cách gộp (nhóm B):** gộp bằng cổng kém 2.65 điểm (mục 5.5); bỏ modality dropout kém 1.96 điểm, chủ yếu ở nhóm tại chỗ.
6. **Góc nhìn là RX (nhóm E):** gộp anten của cùng RX là thay đổi giúp WiFormer ngang AMCS-TCN trên UT-HAR, mà không cần đặc trưng riêng cho bộ dữ liệu này.

### 5.5 Phân tích mô hình (SSHAR-ESP)

**Phân loại theo nhóm.** Chỉ 28/6400 mẫu (0.4 %) bị đoán sang nhóm khác (tại chỗ / di chuyển / tĩnh); lớp tĩnh đúng 1599/1600. Bài toán thực chất là phân biệt **bên trong** nhóm tại chỗ và nhóm di chuyển.

**Confusion matrix** (`full`, cộng 5 fold; hàng là nhãn thật):

| | ngồi | đứng | cúi | ngã | đi | chạy | tĩnh | Recall |
|---|---|---|---|---|---|---|---|---|
| **ngồi** | 733 | 36 | 10 | 21 | 0 | 0 | 0 | 91.6 |
| **đứng** | 19 | 761 | 20 | 0 | 0 | 0 | 0 | 95.1 |
| **cúi** | 2 | 8 | 789 | 1 | 0 | 0 | 0 | 98.6 |
| **ngã** | 16 | 0 | 1 | 781 | 0 | 2 | 0 | 97.6 |
| **đi** | 0 | 0 | 0 | 0 | 786 | 14 | 0 | 98.3 |
| **chạy** | 7 | 0 | 14 | 3 | **166** | 609 | 1 | **76.1** |
| **tĩnh** | 0 | 1 | 0 | 0 | 0 | 0 | 1599 | 99.9 |

Chạy → đi là lỗi lớn nhất (166 mẫu, 49 % tổng lỗi) và gần như một chiều.

**Hai nhánh đều được dùng.** Knock-out (đặt một nhánh bằng 0 lúc test), accuracy 7 lớp:

| Fold | Đủ hai nhánh | Chỉ tốc độ | Chỉ hình dạng |
|---|---|---|---|
| 0 | 93.8 | 87.8 | 44.9 |
| 1 | 93.4 | 93.5 | 80.2 |
| 2 | 94.6 | 94.6 | 66.0 |
| 3 | 94.8 | 89.0 | 64.9 |
| 4 | 96.7 | 93.4 | 32.1 |

Nhờ modality dropout, mô hình vẫn hoạt động khi chỉ còn nhánh tốc độ; đủ hai nhánh thì tốt hơn rõ ở fold 0, 3, 4. Nhánh tốc độ quyết định việc tách đi với chạy (chỉ giữ nhánh hình dạng thì recall chạy còn 0–3 % ở fold 2–4).

**Khối 3 học được hướng thời gian, nhất quán trên mọi fold.** Quá khứ gần bị hạ trọng số (bias khoảng −0.5 đến −1.3) và mọi head đạt bias lớn nhất ở một offset **tương lai** 4–10 khoảnh khắc (0.64–1.6 s sau): mỗi khoảnh khắc "nhìn trước" pha tiếp theo.

| Fold | Bias TB quá khứ (+1…+5), 4 head | Bias TB tương lai (−5…−1), 4 head | Offset có bias lớn nhất |
|---|---|---|---|
| 0 | −0.84, −0.97, −0.76, −0.73 | +0.85, +0.43, +0.59, −0.13 | −4, −8, −5, −9 |
| 1 | −1.15, −1.10, −0.47, −0.67 | +0.94, +0.42, −0.10, +0.02 | −5, −7, −9, −9 |
| 2 | −1.01, −0.68, −0.77, −0.48 | +0.77, +0.39, −0.15, −0.26 | −4, −7, −9, −10 |
| 3 | −1.31, −1.09, −0.82, −0.41 | +0.86, +0.50, −0.08, +0.27 | −5, −7, −8, −4 |
| 4 | −1.19, −0.85, −0.92, −0.54 | +0.64, +0.13, −0.23, +0.20 | −5, −8, −9, −5 |

Cách đọc (Hình 5, đồ thị bias của fold 0): bias được cộng vào điểm attention trước softmax, nên chênh lệch Δ giữa hai offset đổi trọng số attention khoảng e^Δ lần khi nội dung như nhau. Ví dụ head 1 ở fold 0 có bias +1.9 tại offset −5 và khoảng −1.0 tại +1, tức ưu tiên khoảnh khắc 0.8 s sau gấp khoảng 18 lần khoảnh khắc ngay trước. Các head có tầm nhìn khác nhau (đỉnh ở 4, 5, 8, 9 bước), giống nhiều thang thời gian song song. Điều quan trọng không phải hướng "tương lai" mà là **tính bất đối xứng**: nhờ nó, mô hình biết thứ tự và phân biệt được hai hành động có cùng tư thế nhưng ngược chiều (ngồi xuống / đứng lên). Ở offset lớn (|i − j| > 15) bias dao động nhỏ vì có ít cặp khoảnh khắc để học.

**Khối 2 chọn kênh theo nội dung.** Bias vị trí của Khối 2 học được rất nhỏ (|b_sub| ≲ 0.2, |c_cross| ≲ 0.15), nên attention gần như hoàn toàn do nội dung token quyết định. Dù vậy, attention vẫn tốt hơn trung bình (`shape_mean`, −3.33 điểm).

**Kênh nhạy thay đổi giữa các mẫu nhiều hơn giữa các khoảnh khắc** (`channel_sensitivity.py`, tương quan Spearman thứ hạng mức hoạt động của 168 kênh):

| | Hành động tại chỗ | Đi / chạy | Tĩnh (nhiễu nền) |
|---|---|---|---|
| Hai khoảnh khắc **cùng mẫu** | 0.42–0.49 | 0.46–0.53 | 0.48–0.57 |
| Hai **mẫu khác** (cùng người, cùng hoạt động) | 0.21–0.27 | 0.39–0.41 | 0.41–0.45 |

Kênh nào nhạy phụ thuộc vị trí và hướng của người trong lần thực hiện đó, lý giải vì sao gộp có chọn lọc tốt hơn trung bình. Giữa các khoảnh khắc trong một mẫu, thay đổi gần bằng mức nhiễu nền: lợi ích chính của việc chia khoảnh khắc là nắm **trình tự thời gian**.

**Bất biến khi hoán vị RX.** Hoán vị vòng 3 RX lúc test cho dự đoán trùng 100 % ở cả 5 fold (logit lệch tối đa 2·10⁻⁵) — kiểm tra tính đúng của cài đặt; khả năng bền với vị trí RX khác do thí nghiệm chuyển phòng trả lời.

**Gộp bằng cổng thất bại vì "học tham lam".** Với `gate`, g trung bình trên tập test chỉ 0.068: khoảng 93 % đầu ra lấy từ nhánh tốc độ ở mọi lớp. Modality dropout làm `h' = 0` ở một nửa số mẫu train, nên cổng có lợi khi giữ g thấp; khi g nhỏ, gradient về nhánh hình dạng cũng bị nhân với g — một vòng tự củng cố (Wang et al., CVPR 2020). Gộp tuyến tính không gặp vấn đề này vì mỗi chiều đầu ra có trọng số riêng cho cả hai nhánh.

### 5.6 Đi ↔ chạy: lỗi do người, không do kiến trúc

Ba người 10, 11, 14 chiếm 146/166 (88 %) lỗi chạy → đi (recall chạy 8.8 %, 43.8 %, 65.0 %); lỗi trải đều theo vị trí, hướng và lần lặp.

Trọng tâm phổ biên độ (tính đúng như nhánh tốc độ), trung bình 80 mẫu mỗi người:

| Người | Đi (Hz) | Chạy (Hz) | Chạy − đi | Recall chạy |
|---|---|---|---|---|
| 9 | 26.6 | 34.4 | 7.9 | 92.5 % |
| 1 | 30.8 | 36.6 | 5.8 | 66.2 %* |
| 13 | 26.1 | 31.7 | 5.6 | 100 % |
| 4 | 30.2 | 34.7 | 4.5 | 98.8 % |
| 2 | 31.1 | 35.4 | 4.3 | 100 % |
| 12 | 31.6 | 34.7 | 3.0 | 98.8 % |
| 3 | 31.1 | 33.2 | 2.1 | 87.5 % |
| 11 | 30.3 | 32.2 | **1.9** | 43.8 % |
| 14 | 29.7 | 31.2 | **1.5** | 65.0 % |
| 10 | 27.3 | 28.6 | **1.3** | 8.8 % |

\* Người 1: lỗi chủ yếu là chạy → nhóm tại chỗ.

- Bốn người có khoảng cách chạy − đi nhỏ nhất (≤ 2.1 Hz) cũng là bốn người có nhiều lỗi chạy → đi nhất. Người 10 "chạy" với trọng tâm 28.6 Hz, thấp hơn mức **đi** trung bình của cả nhóm (29.5 Hz).
- Mô hình sai rất tự tin (xác suất "đi" trung bình 0.92 với các mẫu chạy bị đoán sai): dấu hiệu của khác biệt giữa người, không phải của mẫu sát ranh giới.
- Không tính lỗi đi/chạy của ba người này (chỉ để chẩn đoán), `full` đạt 95.53 % accuracy 6 hành động.

### 5.7 Độ khó theo từng người

| Người | Fold | Acc 6 hành động | Lỗi tại chỗ | Lỗi đi ↔ chạy | Chạy → tại chỗ |
|---|---|---|---|---|---|
| 2 | 1 | 98.5 | 7 | 0 | 0 |
| 12 | 4 | 97.7 | 10 | 1 | 0 |
| 3 | 2 | 97.5 | 2 | 10 | 0 |
| 13 | 0 | 94.6 | 26 | 0 | 0 |
| 1 | 3 | 94.2 | 1 | 6 | 21 |
| 4 | 4 | 93.8 | 22 | 7 | 1 |
| 9 | 3 | 92.1 | 27 | 8 | 3 |
| 14 | 0 | 88.8 | 24 | 30 | 0 |
| 11 | 2 | 88.1 | 12 | 45 | 0 |
| 10 | 1 | 83.8 | 5 | 73 | 0 |

### 5.8 Chuyển phòng: train `room_02` → test `room_01`

Mô hình của 5 fold chạy trên toàn bộ `room_01` (RX đặt ở vị trí khác), không train lại. Người chia ba nhóm: **A** phòng mới + người mới (người 05–08); **B** người thuộc cặp test/val của fold; **C** người đã có trong tập train của fold.

| Nhóm | WiFormer | CNN-GRU | ResNet1D | AMCS-TCN | Chênh lệch với baseline tốt nhất |
|---|---|---|---|---|---|
| **A: phòng mới + người mới** | **83.21 ± 6.08** | 64.81 ± 3.24 | 64.43 ± 5.60 | 62.98 ± 2.25 | +18.4 |
| B: phòng mới + người chưa train | **82.13 ± 5.81** | 59.60 ± 3.10 | 58.71 ± 7.33 | 57.90 ± 5.59 | +22.5 |
| C: phòng mới + người đã train | **84.08 ± 4.76** | 60.14 ± 4.14 | 61.21 ± 5.90 | 59.35 ± 4.33 | +22.9 |
| Cùng phòng (chéo người) | **92.90 ± 1.78** | 81.81 ± 2.91 | 80.19 ± 7.06 | 73.83 ± 5.49 | +11.1 |

Mọi mô hình dùng z-score theo RX. Với min-max, các baseline sụp khi đổi phòng (nhóm A: CNN-GRU 24.4 %, ResNet1D 18.7 %, gần mức đoán ngẫu nhiên 16.7 %), vì min / max lấy từ tập train ở `room_02` không còn hợp với `room_01`. BiMamba, ViT và THAT: **[chờ]**.

- **WiFormer giảm khoảng 10 điểm khi đổi phòng, các baseline giảm 11–17 điểm**; lợi thế của WiFormer tăng từ 11 điểm (cùng phòng) lên khoảng 18–23 điểm, và thắng ở cả 5 fold.
- **Phòng là yếu tố chính:** ba nhóm A, B, C gần như ngang nhau.
- WiFormer giữ được lớp tĩnh (100 % so với 89 %) và ngồi / đứng (85 / 94 % so với 45 / 51 %); nhầm khác nhóm 96 mẫu so với 375.
- **Lỗi đi → chạy khi đổi phòng do đặc trưng tốc độ bị dịch theo phòng:** trọng tâm phổ lúc đi tăng từ 29.5 Hz (`room_02`) lên 34.3 Hz (`room_01`), cao hơn cả mức chạy ở `room_02` (33.3 Hz); 6 người có mặt ở cả hai phòng đều bị dịch lên. Lỗi này xuất hiện ở cả hai kiến trúc.

## 6. Thảo luận và hạn chế

- **Một seed mỗi fold trên SSHAR-ESP.** McNemar chỉ tính đến ngẫu nhiên của tập test. Các mức chênh lớn (`wo_order`, `no_win`) là chắc chắn; các mức 1.7–2.7 điểm cần thêm seed của `full` để ước lượng dao động khi train. **[chờ]**
- **Chọn checkpoint theo val khá nhiễu.** Train accuracy đạt khoảng 100 %, epoch tốt nhất dao động 19–71, tập val chỉ 2 người. Một run có thể lệch vài điểm ở một fold chỉ vì checkpoint được chọn sớm; vì vậy chỉ kết luận trên trung bình 5 fold.
- **UT-HAR chỉ đo khả năng khớp dữ liệu.** Split ngẫu nhiên thưởng cho mức biên độ tĩnh; hai giao thức cho kết luận ngược nhau về chuẩn hóa (mục 5.3). Trên UT-HAR, ResNet1D và CNN-GRU cao hơn WiFormer khoảng 1 điểm, nhưng thứ hạng đảo ngược khi đánh giá chéo người và chuyển phòng.
- **Baseline BiMamba** dùng mamba_ssm chuẩn (mỗi lớp quét một chiều) thay cho biến thể quét hai chiều của Vision Mamba trong code gốc, và một seed trên UT-HAR bị phân kỳ.
- **Chuyển phòng mới đánh giá một chiều**, với 4 người hoàn toàn mới; mức giảm khoảng 10 điểm chủ yếu do đặc trưng tốc độ bị dịch theo phòng. Cần chuẩn hóa phổ theo phòng hoặc thích nghi miền.
- **Nhánh tốc độ chỉ dùng biên độ**, không có dấu và phụ thuộc môi trường. Dùng thêm pha CSI có thể cho đặc trưng tốc độ ổn định hơn.
- **Đi ↔ chạy với người chạy chậm** là giới hạn chính; có lẽ cần manh mối khác (nhịp bước) hoặc thích nghi theo người.
- **Mô hình quá tự tin khi sai** (52 % lỗi có xác suất > 0.9).
- **Quy tắc kích thước** (W ≈ 0.3 s, L₃ ≈ K/5) mới được kiểm tra trên hai bộ dữ liệu. Độ nhạy theo W trên SSHAR-ESP (W = 96, 0.48 s): **[chờ]**; *(dự kiến)* chênh lệch nhỏ, cho thấy quy tắc không quá nhạy.

## 7. Kết luận

WiFormer v6 mô hình hóa một hoạt động như một chuỗi khoảnh khắc ngắn. Trong mỗi khoảnh khắc, mô hình tách thông tin riêng của từng kênh (hình dạng: Conv trên từng kênh, gộp anten của cùng RX, attention có chọn lọc trên các kênh) khỏi thông tin chung của mọi kênh (tốc độ: phổ biên độ ngắn hạn trung bình). Hai nguồn được gộp tuyến tính với modality dropout, rồi đọc theo thứ tự bằng Transformer thời gian với bias có dấu. Kích thước được suy ra từ tần số lấy mẫu và độ dài chuỗi.

- **Trên benchmark công khai UT-HAR** (chia ngẫu nhiên), WiFormer v6 đạt **97.60 %**, ngang AMCS-TCN (97.36 %) và cách ResNet1D / CNN-GRU khoảng 1 điểm với ít hơn 16 / 4 lần tham số; cách đọc dữ liệu đúng phần cứng (góc nhìn là RX) là yếu tố quyết định.
- **Trên dữ liệu tự thu SSHAR-ESP, chéo người 5 fold**, WiFormer đạt **92.90 %** accuracy 6 hành động, hơn baseline tốt nhất (CNN-GRU) 11.1 điểm và AMCS-TCN 19.1 điểm khi cùng chuẩn hóa và cùng công thức huấn luyện. Chuẩn hóa theo mẫu tốt hơn min-max toàn cục ở cả bảy kiến trúc; với min-max, WiFormer vẫn đạt 89.0 %, còn các baseline chỉ 26–58 %.
- **Ablation** cho thấy mọi thành phần đều có đóng góp, và mỗi thành phần sửa đúng nhóm lỗi nó nhắm tới: cấu trúc thời gian cho ngồi ↔ đứng, gộp kênh có chọn lọc cho ngã ↔ ngồi, nhánh tốc độ cho đi ↔ chạy.
- **Khi đổi phòng** không train lại, WiFormer đạt 83.2 % với người và phòng đều mới, hơn baseline tốt nhất (CNN-GRU, 64.8 %) 18.4 điểm.

Lỗi chính còn lại (chạy → đi ở những người chạy chậm, và đặc trưng tốc độ bị dịch khi đổi phòng) là giới hạn của việc tổng quát hóa sang người và môi trường mới, không phải của kiến trúc.

---

## Phụ lục A. Số tham số và thời gian train

SSHAR-ESP, `training_time` của 100 epoch trên Kaggle, trung bình fold 0–1:

| Biến thể | Params | Thời gian |
|---|---|---|
| full | 453,263 | ~3.0 h |
| gate | 445,136 | ~3.0 h |
| wo_mdrop | 453,263 | ~3.1 h |
| wo_shape | 307,071 | ~0.1 h |
| wo_speed | 447,055 | ~3.1 h |
| shape_mean | 352,991 | ~2.4 h |
| wo_order | 153,047 | ~3.3 h |
| sym_bias | 453,147 | ~3.3 h |
| no_overlap | 453,143 | ~1.65 h |
| no_win | 482,983 | ~1.14 h |

UT-HAR: WiFormer v6 314,403 tham số, khoảng 40 phút / seed; AMCS-TCN 486,535 tham số, khoảng 7 phút / seed (dừng sớm).

Baseline (Kaggle, 100 epoch), tham số và thời gian train trung bình mỗi run:

| Mô hình | SSHAR-ESP: params | SSHAR-ESP: thời gian | UT-HAR: params | UT-HAR: thời gian |
|---|---|---|---|---|
| CNN-GRU | 1,996,167 | ~1.3 h | 1,308,039 | ~11 phút |
| ResNet1D | 5,194,759 | ~0.2 h | 5,124,871 | ~4 phút |
| BiMamba | 652,687 | ~0.4 h | 596,257 | ~17 phút |
| ViT | 6,555,507 | ~0.5 h | 10,575,007 | ~5 phút |
| THAT | 15,036,027 | ~1.0 h | 1,889,511 | ~22 phút |

## Phụ lục B. Tái lập

- Code: [models/wiformer_v6.py](models/wiformer_v6.py), nhánh `wiformer_v6`. Mô tả kỹ thuật và hình: [WiFormer_v6_Architecture.md](WiFormer_v6_Architecture.md).
- Trên SSHAR-ESP, v6 cho khởi tạo và đầu ra trùng với v5 ở mọi biến thể; các run SSHAR z-score được chép từ `results/v5/sshar_cross_user` sang `results/v6/sshar_cross_user/zscore`.
- Lệnh chạy:

```
# SSHAR-ESP, chéo người
python ablation.py --model=wiformer_v6 --data_root=<thư mục chỉ chứa room_02> --dataset=sshar_esp \
    --split_mode=user --case_split=<fold 0..4> --variants full gate wo_shape ...
# UT-HAR, cùng protocol với AMCS-TCN
python ablation.py --model=wiformer_v6 --data_root=<UT_HAR> --dataset=ut_har --variants nonorm \
    --seeds 42 3407 1024 2024 0 --extra --class_weights=1,1,0.8,1,0.8,1.5,2
```

```
# SSHAR-ESP, chéo người, đầu vào min-max toàn cục (phân tích chuẩn hóa, mục 5.3)
python ablation.py --model=wiformer_v6 --data_root=<thư mục chỉ chứa room_02> --dataset=sshar_esp \
    --split_mode=user --case_split=<fold 0..4> --variants minmax
# UT-HAR, z-score theo luồng (phân tích chuẩn hóa, mục 5.3)
python ablation.py --model=wiformer_v6 --data_root=<UT_HAR> --dataset=ut_har --variants full \
    --seeds 42 3407 1024 2024 0 --extra --class_weights=1,1,0.8,1,0.8,1.5,2
```

- Baseline (CNN-GRU, ResNet1D, BiMamba, ViT, THAT): nhánh `baselines`, `main.py --model <tên> --sshar_norm sample|minmax_train` (SSHAR-ESP) hoặc `--ut_har_norm sample|minmax_train` (UT-HAR), cùng các tham số huấn luyện của WiFormer; notebook Kaggle `kaggle_baselines.txt`; bảng tổng hợp `summarize_baselines.py`; chuyển phòng `eval_transfer.py`.
- Hướng dẫn chạy trên Kaggle: [kaggle_cells.txt](kaggle_cells.txt). SSHAR chạy một danh sách fold trong một phiên (`SSHAR_CASES`, tối đa 3 fold).
- Kết quả: `results/v6/`, bảng ánh xạ thư mục → mục bài báo trong `results/v6/README.md`:
  - `ut_har/`: `minmax_cw_5seeds` (chính), `minmax_nocw_5seeds`, `zscore_cw_5seeds`, `groupE_3views_k3l6_5seeds`, `groupE_3views_k3l3_5seeds`;
  - `sshar_cross_user/`: `zscore` (full + ablation, chuyển phòng trong `*_full/transfer_room01`), `minmax`, `extra` (`full_level`, `k2_nobias`), `summary`, `baselines/{zscore,minmax}` (kèm `summary_table.md` và chuyển phòng trong `<norm>/summary/transfer_room01_<model>.md`);
  - `ut_har/baselines/{zscore,minmax}` (kèm `summary_table.md`), `ut_har/baselines/_check_bimamba_protocol` (BiMamba theo giao thức của code gốc, nhánh `bimamba_ut_check`).
  
  Thư mục `results/` không nằm trong git.
- Hình 1–5 và các script vẽ nằm trong `doc/` (không nằm trong git): `doc/src/draw_v6_paper_figs.py` (Hình 1–2), `doc/src/draw_v6_block_figs.py` (Hình 3–5), `doc/src/compute_speed_spectra.py` (dữ liệu phổ cho Hình 4).
