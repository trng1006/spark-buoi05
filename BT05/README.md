# Bài tập 5. Khảo sát maxDepth

## 1. Yêu cầu
- Khảo sát tham số `maxDepth` của Decision Tree ở `{3, 5, 10}`, ghi lại Accuracy trên cả tập train và tập test để phát hiện hiện tượng quá khớp (overfitting).

## 2. Cách làm
- Chạy `BT05/bt05.py` huấn luyện 3 cây quyết định (`seed=42`, `maxBins=5111`) lần lượt với `maxDepth = 3, 5, 10` và đo cả Train Accuracy, Test Accuracy và thời gian huấn luyện.

## 3. Kết quả
| `maxDepth` | Train Accuracy | Test Accuracy | Chênh lệch (Train − Test) | Thời gian fit (s) |
|---|---|---|---|---|
| 3 | 0.5013 | 0.5058 | -0.0045 | 1.05 |
| 5 | 0.5085 | 0.5080 | +0.0006 | 3.18 |
| 10 | **0.6145** | **0.6027** | **+0.0117** | **45.96** |

![Minh chứng BT05: Khảo sát maxDepth = 3, 5, 10 của Decision Tree](bt05_1.png)

*Minh chứng BT05: Khảo sát maxDepth = 3, 5, 10 của Decision Tree*

## 4. Nhận xét ngắn
- Ở `maxDepth = 3` và `5`, cây còn quá nông (underfitting nhẹ) nên Accuracy chỉ ~0.506–0.508; tăng lên `maxDepth = 10` giúp Test Accuracy vọt lên **0.6027** (+9.47 điểm %) vì cây đủ sâu để tách sâu hơn theo `brandIndex` và khoảng giá.
- Dấu hiệu quá khớp mới bắt đầu xuất hiện nhẹ tại `maxDepth = 10` (khoảng cách Train−Test tăng từ `0.0006` lên `0.0117`), đổi lại thời gian huấn luyện tăng gấp **14.5×** (`3.18s → 45.96s`) do `maxBins=5111`.
