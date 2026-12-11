# Bài tập 12. Bài toán nhị phân cho GBT

## 1. Yêu cầu
- Tính trung vị `price` bằng `approxQuantile`, tạo nhãn nhị phân `label = 1` nếu `price >= median`, loại `price` khỏi đặc trưng, huấn luyện đủ 4 mô hình (gồm `GBTClassifier`) và đánh giá bằng `areaUnderROC` + `accuracy`.

## 2. Cách làm
- Chạy `BT12/bt12.py` dùng đúng 2 đặc trưng `(salesRank, brandIndex)` để tránh rò rỉ nhãn, huấn luyện Decision Tree, Random Forest (20 cây), Logistic Regression và `GBTClassifier(maxIter=15, maxBins=max_bins)`.

## 3. Kết quả
- Giá trị trung vị `price` (tính bằng `approxQuantile` trên tập train): **16.95 USD** (`label = 1` nếu `price >= 16.95`, ngược lại `0`; loại `price` khỏi đặc trưng).

| Mô hình | Area Under ROC (AUC) | Accuracy | F1 (weighted) | Thời gian fit (s) |
|---|---|---|---|---|
| Decision Tree | **0.6494** | **0.6219** | 0.5707 | 2.64 |
| Random Forest (20 trees) | **0.6976** | **0.6458** | 0.6173 | 37.55 |
| Logistic Regression | **0.5528** | **0.5356** | 0.5273 | 1.72 |
| Gradient Boosted Trees | **0.7882** | **0.7432** | 0.7424 | 36.02 |

![Minh chứng BT12: Kết quả 4 mô hình trên bài toán nhị phân giá](bt12_1.png)

*Minh chứng BT12: Kết quả 4 mô hình trên bài toán nhị phân giá*

![Biểu đồ BT12: So sánh AUC và Accuracy của 4 mô hình (gồm GBTClassifier)](bt12_2.png)

*Biểu đồ BT12: So sánh AUC và Accuracy của 4 mô hình (gồm GBTClassifier)*

## 4. Nhận xét ngắn
- Khi chuyển sang bài toán phân loại nhị phân (`{0, 1}`), `GBTClassifier` hoạt động hoàn toàn trơn tru và đạt hiệu năng cạnh tranh cao nhờ học nối tiếp sửa lỗi phần dư của các cây trước.
- Loại bỏ `price` khỏi vector đặc trưng là bước bắt buộc: nếu giữ lại `price`, mọi mô hình cây sẽ tách hoàn hảo tại đúng ngưỡng trung vị và cho AUC/Accuracy giả tạo bằng `1.0000` (target leakage).
