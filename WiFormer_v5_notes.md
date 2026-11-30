# WiFormer v5: ghi chú cần làm rõ sau

## 1. "Mô hình đã học gì" (slide 7 / bản thảo mục 5.5)

Nội dung đang dùng trên slide:
- Knock-out: chỉ nhánh tốc độ đạt 88–94 %, có cả hai nhánh đạt 93–97 %.
- Bias Khối 3 nhất quán qua 5 fold: hạ trọng số quá khứ gần, các head nhìn trước 0.6–1.6 s.
- Bias Khối 2 gần bằng 0: attention dựa vào nội dung token.
- Hoán vị các RX: dự đoán trùng 100 %.
- Hình gợi ý: đường bias b[i − j] của 4 head.

Từng ý dưới đây ghi rõ đã có bằng chứng gì và còn thiếu gì.

### Knock-out
- **Đã có:** `view_contribution.json` của 5 fold `full`. Các con số là accuracy **7 lớp** trên tập test.

  | Fold | Đủ hai nhánh | Chỉ tốc độ | Chỉ hình dạng |
  |---|---|---|---|
  | 0 | 93.8 | 87.8 | 44.9 |
  | 1 | 93.4 | 93.5 | 80.2 |
  | 2 | 94.6 | 94.6 | 66.0 |
  | 3 | 94.8 | 89.0 | 64.9 |
  | 4 | 96.7 | 93.4 | 32.1 |

- **Cần làm rõ:**
  - Đổi sang accuracy 6 hành động cho thống nhất với thước đo chính.
  - Khi train có modality dropout, nên tình huống "chỉ tốc độ" mô hình **đã gặp**, còn "chỉ hình dạng" thì **chưa từng gặp**. Hai cột knock-out vì vậy không so trực tiếp được với nhau. Cần nói rõ khi trình bày, hoặc thay bằng ablation (`wo_shape`, `wo_speed`).
  - Thêm knock-out theo từng lớp (đã có `recall_by_class` trong file).

### Bias Khối 3 (nhìn trước 0.6–1.6 s)
- **Đã có:** `block3_bias.json` của 5 fold. Ở cả 5 fold, bias trung bình ở offset +1…+5 (quá khứ) âm, và mọi head đạt bias lớn nhất ở offset −4…−10 (tương lai), nhất quán.
- **Cần làm rõ:**
  - Bias chỉ là **một phần** của attention, phần còn lại do nội dung Q·K quyết định. Cần trích **attention map thật** (trung bình theo lớp, theo head, theo lớp Transformer) để xác nhận mô hình thực sự nhìn về phía trước.
  - Thử lật ngược thứ tự thời gian của mẫu test và xem dự đoán ngồi ↔ đứng có đảo theo không.
  - Vẽ đường `b[h, i − j]` cho 4 head, cả 5 fold.

### Bias Khối 2 (gần bằng 0)
- **Đã có:** `block2_bias.json`. Đã xem fold 0: |b_sub| < 0.12, |c_cross| < 0.05.
- **Cần làm rõ:**
  - Kiểm tra cả 5 fold.
  - Bias gần 0 **không có nghĩa** là attention phân bố đều. Cần đo attention thật: entropy, các kênh (RX, subcarrier) được chú ý nhiều nhất, có ổn định giữa các mẫu và các lớp không, có trùng với các kênh dao động mạnh không.
  - Liên hệ với ablation `shape_mean` (−3.3 điểm, lỗi ngã ↔ ngồi từ 37 lên 115): attention chọn kênh nào khi phân biệt ngã với ngồi?

### Hoán vị RX (trùng 100 %)
- **Đã có:** `rx_permutation.json` của 5 fold. Tỉ lệ trùng = 1.0, logit lệch tối đa khoảng 1e-5.
- **Cần làm rõ / cách trình bày:**
  - Đây là kiểm tra tính đúng của cài đặt. Kết quả **được đảm bảo bởi cấu tạo** của mô hình, không phải phát hiện thực nghiệm.
  - Mới thử một kiểu hoán vị (hoán vị vòng). Có thể thử thêm các kiểu còn lại.
  - Bất biến hoán vị **không có nghĩa** là bền khi đặt RX ở vị trí khác. Câu hỏi đó do thí nghiệm chuyển phòng (`eval_transfer.py`, `room_01`) trả lời.

## 2. Việc đang chờ
- Chuyển phòng `room_01` (`full`, 5 fold, nhóm A/B/C): đang chạy local bằng `eval_transfer.py`.
- UT-HAR với `--mod_drop=0` (seed 42): đang chạy trên Kaggle.
