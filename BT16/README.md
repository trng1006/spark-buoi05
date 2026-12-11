# Bài tập 16. Khảo sát số cây trong app.py

## 1. Yêu cầu
- Chạy lại `app.py` ở chế độ `local[*]` với `numTrees = 50` và `100`, ghi lại Accuracy và thời gian chạy, lập bảng so sánh.

## 2. Cách làm
- Chạy `amazon_lab/app.py` (sao lưu tại `BT16/app.py`) bằng `spark-submit --master 'local[*]'` lần lượt với `NUM_TREES=50` và `NUM_TREES=100`.

## 3. Kết quả
| `numTrees` | `maxBins` | Accuracy | Thời gian `fit()` (s) | Tổng thời gian chạy (s) |
|---|---|---|---|---|
| **50** | 5.111 | 0.5087 | 103.61 | 111.57 |
| **100** | 5.111 | **0.5121** (+0.34 điểm %) | **204.27** (×1.97) | **213.00** (×1.91) |

![Minh chứng BT16: Chạy app.py với numTrees=50 và numTrees=100 ở chế độ local[*]](bt16_1.png)

*Minh chứng BT16: Chạy app.py với numTrees=50 và numTrees=100 ở chế độ local[*]*

## 4. Nhận xét ngắn
- Tăng gấp đôi số cây từ 50 lên 100 làm thời gian chạy tăng gần đúng **2×** (`111.57s → 213.00s`), nhưng Accuracy chỉ nhích nhẹ **+0.34 điểm %** (`0.5087 → 0.5121`).
- Xác nhận hiệu suất giảm dần (diminishing returns) của việc tăng `numTrees` khi giữ nguyên độ sâu cây và đặc trưng thô.
