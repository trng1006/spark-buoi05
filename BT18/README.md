# Bài tập 18. Biểu đồ so sánh các mô hình

## 1. Yêu cầu
- Gộp kết quả 4 mô hình (Decision Tree, Random Forest, Logistic Regression, GBT) thành DataFrame, chuyển sang pandas bằng `toPandas()`, vẽ biểu đồ cột so sánh Accuracy và giải thích thông báo lỗi của GBT trên nhãn nhiều lớp.

## 2. Cách làm
- Thực hiện trong `amazon_lab/buoi05_mllib_cluster.ipynb`, xuất kết quả sang `main_models_compare.csv` và vẽ biểu đồ cột `bt18_1.png` (bao gồm cả phiên bản Logistic Regression Z-score + One-Hot để đối chiếu trực quan).

## 3. Kết quả
- **Thông báo lỗi thật của `GBTClassifier` trên nhãn 23 lớp:**
  ```text
  java.lang.RuntimeException: Labels MUST be in {0, 1}, but got 8.0
  ```
- **Giải thích:** Trong Apache Spark MLlib (kể cả bản 3.5.3), `GBTClassifier` chỉ cài đặt hàm mất mát nhị phân (`logistic` loss cho 2 lớp `{0, 1}`), chưa hỗ trợ softmax đa lớp. Khi dữ liệu có 23 nhãn (`0.0`..`22.0`), ngay khi executor gặp bản ghi có nhãn `8.0` ngoài `{0, 1}`, Spark ném ngoại lệ `RuntimeException`.

| Mô hình | Accuracy | F1 | Ghi chú |
|---|---|---|---|
| Decision Tree | 0.5080 | 0.3649 | Chạy thành công (23 lớp) |
| Random Forest (20 cây) | 0.5107 | 0.3632 | Cao nhất trong nhóm dùng đặc trưng thô |
| Logistic Regression (raw) | 0.4965 | 0.3376 | Thấp nhất do chưa chuẩn hóa & chưa one-hot |
| **Logistic Regression (Z-score + OHE)** | **0.7611** | **0.7449** | **Cao nhất toàn bộ thử nghiệm** |
| Gradient Boosted Trees | `NULL` | `NULL` | Lỗi `Labels MUST be in {0, 1}` |

![Biểu đồ BT18: So sánh Accuracy giữa các mô hình Spark MLlib (kèm ghi chú lỗi GBT)](bt18_1.png)

*Biểu đồ BT18: So sánh Accuracy giữa các mô hình Spark MLlib (kèm ghi chú lỗi GBT)*

## 4. Nhận xét ngắn
- Biểu đồ cho thấy rõ hai thông điệp cốt lõi của Buổi 05: (1) chọn đúng biểu diễn đặc trưng (Z-score + One-Hot) mang lại bước nhảy chất lượng lớn hơn nhiều so với chỉ đổi thuật toán trên đặc trưng thô; (2) cần kiểm tra ràng buộc thuật toán (`GBTClassifier` chỉ nhận nhãn nhị phân) trước khi đưa vào Pipeline.
