# Bài tập 11. Đo ảnh hưởng của rò rỉ thông tin khi tiền xử lý

## 1. Yêu cầu
- Thực hiện thí nghiệm đối chứng: (a) cách sai fit tiền xử lý trên toàn bộ `df` rồi mới chia; (b) cách đúng gộp `StringIndexer`, `VectorAssembler`, `RandomForestClassifier` vào cùng Pipeline chỉ fit trên `train_df`; (c) đếm dòng test chứa thương hiệu mới và cách `handleInvalid='keep'` xử lý; (d) so sánh và giải thích.

## 2. Cách làm
- Chạy `BT11/bt11.py` (cùng `seed=42`, `numTrees=20`) cho hai quy trình đối chứng và dùng `left_anti` join đếm chính xác số dòng test có `brand` chưa gặp trong `train_df`.

## 3. Kết quả
| Phương pháp | Số mẫu Train | Số mẫu Test | Accuracy | F1 (weighted) |
|---|---|---|---|---|
| (a) Cách sai (fit Pipeline trên toàn bộ `df` → split) | 47,376 | 11,989 | **0.5110** | 0.3640 |
| (b) Cách đúng (split → fit Pipeline đầy đủ trên `train`) | 47,376 | 11,989 | **0.5107** | 0.3632 |

- Chênh lệch (Sai − Đúng): **+0.03 điểm %** Accuracy.
- Số thương hiệu riêng biệt ở tập train: **5,110**.
- Số dòng tập test có thương hiệu **chưa từng xuất hiện ở train**: **637 / 11,989 (5.31%)**.
- `handleInvalid='keep'` đã gán toàn bộ **637** dòng test chứa thương hiệu mới vào một chỉ số riêng cuối cùng (`brandIndex = 5110.0`) thay vì làm văng lỗi hoặc xóa dòng.

![Minh chứng BT11: Thí nghiệm đối chứng rò rỉ dữ liệu khi tiền xử lý](bt11_1.png)

*Minh chứng BT11: Thí nghiệm đối chứng rò rỉ dữ liệu khi tiền xử lý*

## 4. Nhận xét ngắn
- Khi fit `StringIndexer` trên toàn bộ dữ liệu, bảng tần suất thương hiệu và toàn bộ tập nhãn (kể cả các thương hiệu chỉ xuất hiện ở test) đã bị lộ sang pha huấn luyện, khiến bộ đánh giá không còn mô phỏng đúng tình huống gặp thương hiệu lạ ngoài thực tế.
- Với dữ liệu có hàng nghìn thương hiệu dài đuôi, tỷ lệ thương hiệu chưa gặp ở tập test là đáng kể; cách đúng đặt toàn bộ tiền xử lý và mô hình vào cùng một `Pipeline` và chỉ gọi `.fit(train_df)` là nguyên tắc bắt buộc để loại bỏ data leakage.
