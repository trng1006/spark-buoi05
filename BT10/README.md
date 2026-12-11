# Bài tập 10. Tính ổn định của kết quả

## 1. Yêu cầu
- Chia dữ liệu bằng `randomSplit([0.8, 0.2])` với 3 seed `(42, 7, 2024)`, huấn luyện Random Forest (`numTrees=20`), ghi lại Accuracy và rút ra khuyến nghị báo cáo kết quả.

## 2. Cách làm
- Chạy `BT10/bt10.py` lặp qua 3 seed, mỗi lần fit sạch Pipeline tiền xử lý chỉ trên `train` mới tương ứng và đánh giá trên `test`.

## 3. Kết quả
| Seed | Số mẫu Train | Số mẫu Test | Accuracy | F1 (weighted) |
|---|---|---|---|---|
| `42` | 47.376 | 11.989 | 0.5107 | 0.3632 |
| `7` | 47.459 | 11.906 | **0.5224** | **0.3804** |
| `2024` | 47.546 | 11.819 | 0.5126 | 0.3667 |
| **Tổng hợp** | — | — | **TB = 0.5152** | **Biên độ = 0.0117 (1.17 điểm %)** |

![Minh chứng BT10: Độ ổn định Random Forest qua 3 seed (42, 7, 2024)](bt10_1.png)

*Minh chứng BT10: Độ ổn định Random Forest qua 3 seed (42, 7, 2024)*

## 4. Nhận xét ngắn
- Chỉ đổi `seed` chia tập dữ liệu đã tạo ra dao động **1.17 điểm %** Accuracy (`0.5107` đến `0.5224`), lớn hơn cả chênh lệch giữa Decision Tree (`0.5080`) và Random Forest (`0.5107`) ở một lần chạy đơn lẻ.
- **Khuyến nghị:** Luôn cố định và công bố `seed` để tái lập kết quả, đồng thời chạy lặp nhiều seed (hoặc k-fold cross-validation) và báo cáo `trung bình ± độ lệch chuẩn` thay vì kết luận dựa trên 1 lần chia duy nhất.
