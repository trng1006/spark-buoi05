# Bài tập 24. Thiết kế thí nghiệm lặp lại

## 1. Yêu cầu
- Chạy mỗi mô hình (Decision Tree, Random Forest, Logistic Regression) 5 lần với 5 seed khác nhau của `randomSplit`, báo cáo `trung bình ± độ lệch chuẩn`, phân tích xem chênh lệch đã đủ lớn để kết luận chưa và nêu hạn chế khi chỉ có 5 lần chạy.

## 2. Cách làm
- Chạy `BT24/bt24.py` với 5 seed `(42, 7, 2024, 123, 999)`, mỗi seed fit Pipeline sạch trên tập train tương ứng, tính trung bình và độ lệch chuẩn mẫu, vẽ biểu đồ thanh sai số `bt24_2.png`.

## 3. Kết quả
| Mô hình | Seed 42 | Seed 7 | Seed 2024 | Seed 123 | Seed 999 | **Trung bình ± Độ lệch chuẩn** |
|---|---|---|---|---|---|---|
| Decision Tree | 0.5080 | 0.5188 | 0.5132 | 0.5178 | 0.5179 | **0.5151 ± 0.0046** |
| Random Forest (20 cây) | 0.5107 | 0.5224 | 0.5126 | 0.5046 | 0.5062 | **0.5113 ± 0.0070** |
| Logistic Regression (raw) | 0.4965 | 0.5060 | 0.4949 | 0.4942 | 0.4901 | **0.4963 ± 0.0059** |

![Minh chứng BT24: Kết quả chạy lặp 5 seed cho DT, RF, LR](bt24_1.png)

*Minh chứng BT24: Kết quả chạy lặp 5 seed cho DT, RF, LR*

![Biểu đồ BT24: Accuracy trung bình ± độ lệch chuẩn qua 5 seed độc lập](bt24_2.png)

*Biểu đồ BT24: Accuracy trung bình ± độ lệch chuẩn qua 5 seed độc lập*

## 4. Nhận xét ngắn
- **Kết luận so sánh:** Khoảng dao động (`mean ± std`) của **Decision Tree (`[0.5105, 0.5197]`)** và **Random Forest (`[0.5043, 0.5183]`)** **chồng lấn mạnh lên nhau** (chênh lệch trung bình chỉ `0.0038`, nhỏ hơn 1 độ lệch chuẩn) → **chưa đủ bằng chứng thống kê để kết luận Decision Tree tốt hơn Random Forest** trên bộ đặc trưng thô này. Ngược lại, cả hai mô hình cây đều tách biệt rõ ràng phía trên Logistic Regression thô (`[0.4904, 0.5022]`).
- **Hạn chế khi chỉ chạy `n = 5` lần:** (1) Số bậc tự do quá nhỏ (`df = 4`) khiến ước lượng độ lệch chuẩn kém ổn định và lực kiểm định thống kê (statistical power) thấp; (2) 5 lần `randomSplit` dùng chung một tập dữ liệu nên các tập train/test chồng lấn tới ~64%, vi phạm giả định độc lập hoàn toàn của kiểm định t-test chuẩn (nên kết hợp k-fold CV lặp lại hoặc kiểm định McNemar/paired t-test hiệu chỉnh).
