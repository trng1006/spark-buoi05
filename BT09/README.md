# Bài tập 9. Chuẩn hóa đặc trưng

## 1. Yêu cầu
- Thêm `StandardScaler(inputCol='features', outputCol='scaledFeatures', withStd=True, withMean=False)` và so sánh Accuracy + số vòng lặp hội tụ của Logistic Regression trên `features` và `scaledFeatures`.

## 2. Cách làm
- Chạy `BT09/bt09.py` fit `StandardScaler` trên `train`, huấn luyện 2 mô hình `LogisticRegression(maxIter=50)` trên `features` và `scaledFeatures`, đọc `summary.totalIterations`.

## 3. Kết quả
| Đầu vào đặc trưng | Accuracy | Số vòng lặp hội tụ (`totalIterations`) | Thời gian fit (giây) |
|---|---|---|---|
| `features` (chưa chuẩn hóa) | 0.4959 | 50 (chạm trần `maxIter`) | 3.39 |
| `scaledFeatures` (`withStd=True, withMean=False`) | 0.4959 | 50 (chạm trần `maxIter`) | **1.98** (nhanh hơn 41.6%) |

![Minh chứng BT09: So sánh Logistic Regression trước và sau StandardScaler](bt09_1.png)

*Minh chứng BT09: So sánh Logistic Regression trước và sau StandardScaler*

## 4. Nhận xét ngắn
- Sau chuẩn hóa, thời gian tối ưu L-BFGS giảm **41.6%** (`3.39s → 1.98s`), nhưng Accuracy vẫn đứng ở `0.4959` vì bản thân vector `features` vẫn giữ nguyên `brandIndex` dạng số nguyên thứ tự (không có ý nghĩa tuyến tính) — chỉ khi kết hợp `OneHotEncoder(brandIndex)` + `StandardScaler(withMean=True)` như Mục C.3(5), Accuracy mới tăng lên **0.7611**.
- Chuẩn hóa quan trọng với Logistic Regression vì thuật toán tối ưu dựa trên gradient/độ cong hàm mất mát (nhạy mạnh với thang đo `salesRank` ~10⁶ so với `price` ~10¹), trong khi cây quyết định chỉ dựa trên thứ tự ngưỡng chia (`x <= t`) nên bất biến trước phép co giãn đơn điệu.
