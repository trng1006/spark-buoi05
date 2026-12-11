# Bài tập 6. Các độ đo phân loại khác

## 1. Yêu cầu
- Tính thêm `f1`, `weightedPrecision`, `weightedRecall` bên cạnh `accuracy` bằng `MulticlassClassificationEvaluator` cho Decision Tree và Random Forest.

## 2. Cách làm
- Chạy `BT06/bt06.py` đánh giá 4 độ đo trên tập dự đoán của Decision Tree và Random Forest (20 cây, `seed=42`).

## 3. Kết quả
| Mô hình | Accuracy | F1 (weighted) | Weighted Precision | Weighted Recall |
|---|---|---|---|---|
| Decision Tree | 0.5080 | **0.3649** | 0.3658 | 0.5080 |
| Random Forest (20 cây) | **0.5107** | 0.3632 | **0.4718** | **0.5107** |

![Minh chứng BT06: Bảng 4 độ đo phân loại cho Decision Tree và Random Forest](bt06_1.png)

*Minh chứng BT06: Bảng 4 độ đo phân loại cho Decision Tree và Random Forest*

## 4. Nhận xét ngắn
- Trong phân loại đa lớp, `weightedRecall` luôn bằng đúng `Accuracy`. Cả hai mô hình đều có **F1 thấp hơn Accuracy ~14.5 điểm %** (`~0.364` vs `~0.510`), phản ánh rõ tình trạng dự đoán lệch về lớp đa số (`Instrument Accessories`).
- Random Forest có `Weighted Precision` cao hơn rõ rệt (`0.4718` vs `0.3658`) nhờ tổng hợp nhiều cây giảm lỗi dương tính giả trên một số lớp phụ.
