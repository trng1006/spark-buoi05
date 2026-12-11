# Bài tập 8. Khảo sát numTrees

## 1. Yêu cầu
- Khảo sát số cây `numTrees = 10, 20, 50` của Random Forest, đo thời gian huấn luyện bằng `time.time()` và lập bảng so sánh.

## 2. Cách làm
- Chạy `BT08/bt08.py` huấn luyện tuần tự Random Forest (`maxBins=5111`, `seed=42`) trên tập `train` đã `cache()` với `numTrees = 10, 20, 50` và vẽ biểu đồ 2 trục (`bt08_2.png`).

## 3. Kết quả
| `numTrees` | Accuracy | F1 (weighted) | Thời gian huấn luyện (giây) |
|---|---|---|---|
| 10 | **0.5114** | **0.3665** | **19.85** |
| 20 | 0.5107 | 0.3632 | 39.89 |
| 50 | 0.5087 | 0.3605 | **101.03** |

![Minh chứng BT08: Kết quả khảo sát numTrees = 10, 20, 50](bt08_1.png)

*Minh chứng BT08: Kết quả khảo sát numTrees = 10, 20, 50*

![Biểu đồ BT08: Đánh đổi giữa numTrees, Accuracy và thời gian huấn luyện](bt08_2.png)

*Biểu đồ BT08: Đánh đổi giữa numTrees, Accuracy và thời gian huấn luyện*

## 4. Nhận xét ngắn
- Thời gian huấn luyện tăng **tuyến tính theo số cây** (~2 giây/cây: `19.85s → 39.89s → 101.03s`), nhưng Accuracy hầu như bão hòa và thậm chí giảm nhẹ (`0.5114 → 0.5087`) khi `maxDepth=5` quá nông khiến mọi cây đều bị giới hạn bởi cùng một nút gốc mất cân bằng.
- Kết luận thực tiễn: với dữ liệu chỉ có 3 đặc trưng và cây nông, tăng `numTrees` tốn gấp 5× thời gian nhưng không cải thiện độ chính xác bằng việc tăng `maxDepth` (BT05) hay đổi biểu diễn đặc trưng (Z-score + One-Hot).
