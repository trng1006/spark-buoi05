# Bài tập 23. Bài toán hồi quy dự đoán giá

## 1. Yêu cầu
- Xây dựng bài toán hồi quy dự đoán `price` từ `salesRank` và `brandIndex` bằng `LinearRegression`, `RandomForestRegressor` và đối chiếu với mô hình cơ sở luôn dự đoán bằng giá trung bình tập train theo `RMSE`, `MAE`, `R²`.

## 2. Cách làm
- Chạy `BT23/bt23.py` trên cùng chia train/test (`seed=42`, giá trung bình tập train = **50.64 USD**), đánh giá bằng `RegressionEvaluator`.

## 3. Kết quả
| Mô hình hồi quy | RMSE (USD) | MAE (USD) | R² |
|---|---|---|---|
| Baseline (luôn đoán giá TB train = 50.64) | 148.7745 | 54.2238 | 0.0000 |
| **`LinearRegression`** | **148.3405** | **53.7238** | **+0.0058** |
| `RandomForestRegressor` (20 cây, `maxBins=5111`) | 800.0937 | 271.1754 | **-27.9221** |

![Minh chứng BT23: So sánh RMSE, MAE, R² của Baseline, LinearRegression và RandomForestRegressor](bt23_1.png)

*Minh chứng BT23: So sánh RMSE, MAE, R² của Baseline, LinearRegression và RandomForestRegressor*

## 4. Nhận xét ngắn
- `LinearRegression` chỉ cải thiện cực nhỏ so với Baseline (`R² = 0.0058`, RMSE giảm 0.43 USD), chứng tỏ chỉ dùng 2 đặc trưng `salesRank` và `brandIndex` dạng số nguyên hầu như không giải thích được phương sai giá sản phẩm.
- Đáng chú ý, `RandomForestRegressor` có `RMSE = 800.09` và `R² = -27.92` (tệ hơn nhiều so với đoán trung bình!) do **quá khớp cực mạnh vào các giá trị ngoại lai lớn (`price` lên tới 15.719 USD ở BT02)** kết hợp với phân tách theo 5.111 nhóm `brandIndex` (một vài thương hiệu chỉ có 1–2 sản phẩm cực đắt kéo vọt giá dự đoán ở nút lá). Bài toán dự đoán giá cần biến đổi `log1p(price)`, lọc ngoại lai và bổ sung đặc trưng văn bản (`title`, `description`, `categories`).
