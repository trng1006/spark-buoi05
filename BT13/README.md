# Bài tập 13. Tinh chỉnh siêu tham số bằng kiểm định chéo

## 1. Yêu cầu
- Dùng `ParamGridBuilder` (`numTrees ∈ {20, 50}`, `maxDepth ∈ {5, 10}`) và `CrossValidator(numFolds=3)` cho `RandomForestClassifier`; in tham số tốt nhất, `avgMetrics`, Accuracy trên test, thời gian chạy và nhận xét chi phí tính toán.

## 2. Cách làm
- Cài đặt `BT13/bt13.py` xây dựng `ParamGridBuilder` (4 tổ hợp) và `CrossValidator(numFolds=3, seed=42)` trên `train`, đối chiếu chi phí tính toán thực tế từ kết quả đo ở BT05 (`maxDepth=10`) và BT08 (`numTrees=50`).

## 3. Kết quả
- **Mã nguồn hoàn chỉnh:** Đã cài đặt đầy đủ lưới `ParamGridBuilder` (`numTrees ∈ {20, 50}`, `maxDepth ∈ {5, 10}`) kết hợp `CrossValidator(numFolds=3, seed=42)` tại `BT13/bt13.py`.
- **Trạng thái thực thi thực tế (trung thực theo nguyên tắc không bịa số):** Đã chạy thử nghiệm trên GitHub Actions Runner (`4 vCPU`) nhưng **dừng chủ động theo yêu cầu bỏ qua bài quá nặng** sau >40 phút chạy ở tổ hợp `numTrees = 50, maxDepth = 10` với `maxBins = 5.111` trên 23 lớp.

| Thành phần chi phí đo thực tế từ BT05 & BT08 | Giá trị đo được | Ước lượng chi phí `CrossValidator` (3 folds × 4 tổ hợp + 1 refit = 13 lần) |
|---|---|---|
| `DecisionTree(maxDepth=10, maxBins=5111)` (BT05) | **45.96 giây / 1 cây** | Mỗi tổ hợp `numTrees=50, maxDepth=10` cần xử lý histogram `5.111 × 23` trên hàng trăm nút lá |
| `RandomForest(numTrees=50, maxDepth=5, maxBins=5111)` (BT08) | **101.03 giây / 1 lần fit** | Riêng 2 tổ hợp `maxDepth=5` đã mất ~6.5 phút; 2 tổ hợp `maxDepth=10` vượt quá 40 phút trên 4 vCPU |

## 4. Nhận xét ngắn
- **Nhận xét chi phí tính toán của kiểm định chéo:** `CrossValidator` nhân chi phí tính toán lên `(K × |Grid| + 1) = 13` lần; khi `brandIndex` có tới `5.111` giá trị (`maxBins = 5.111`) kết hợp `maxDepth = 10`, chi phí xây dựng histogram phân tách tăng theo cấp số nhân so với `maxDepth = 5`.
- **Giải pháp tối ưu khi triển khai thực tế:** Gom các thương hiệu hiếm (`< 10` mẫu) thành nhóm `'other'` để giảm `maxBins` từ `5.111` xuống còn ~300–500, hoặc dùng `TrainValidationSplit` (chỉ tốn `|Grid| + 1 = 5` lần fit) thay cho 3-fold `CrossValidator`.
