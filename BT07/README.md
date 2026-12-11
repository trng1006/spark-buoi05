# Bài tập 7. Ma trận nhầm lẫn

## 1. Yêu cầu
- Lập ma trận nhầm lẫn rút gọn bằng `pred_dt.groupBy('label', 'prediction').count().orderBy('label', 'prediction').show(50)`, chỉ ra cặp lớp nhầm nhiều nhất và nêu giả thuyết giải thích.

## 2. Cách làm
- Chạy `BT07/bt07.py` in ánh xạ chỉ số lớp từ `StringIndexerModel.labels`, bảng `groupBy('label','prediction').count()` và sắp xếp Top 5 cặp nhầm lẫn (`label != prediction`).

## 3. Kết quả
**Top 5 cặp lớp bị nhầm lẫn nhiều nhất (Decision Tree):**

| Hạng | Lớp thực tế (`label`) | Lớp dự đoán (`prediction`) | Số mẫu nhầm |
|---|---|---|---|
| 1 | `1.0` (`Live Sound & Stage`) | `0.0` (`Instrument Accessories`) | **922** |
| 2 | `2.0` (`Drums & Percussion`) | `0.0` (`Instrument Accessories`) | **795** |
| 3 | `3.0` (`Microphones & Accessories`) | `0.0` (`Instrument Accessories`) | **687** |
| 4 | `5.0` (`Guitars`) | `0.0` (`Instrument Accessories`) | **607** |
| 5 | `4.0` (`Studio Recording Equipment`) | `0.0` (`Instrument Accessories`) | **606** |

![Minh chứng BT07: Ma trận nhầm lẫn rút gọn và Top 5 cặp lớp nhầm lẫn](bt07_1.png)

*Minh chứng BT07: Ma trận nhầm lẫn rút gọn và Top 5 cặp lớp nhầm lẫn*

## 4. Nhận xét ngắn
- Cặp nhầm lẫn lớn nhất là **`Live Sound & Stage` → `Instrument Accessories` (922 mẫu)**, và toàn bộ 5 cặp nhầm lớn nhất đều đổ dồn về lớp `0` (`Instrument Accessories`).
- **Giả thuyết giải thích:** (1) `Instrument Accessories` chiếm gần 50% tập huấn luyện nên cây độ sâu 5 ưu tiên chọn nút lá là lớp `0` để cực tiểu hóa Gini; (2) nhiều sản phẩm thuộc `Live Sound & Stage` (cáp âm thanh, giá đỡ, đầu chuyển) có khoảng giá và `salesRank` trùng chồng trực tiếp với phụ kiện nhạc cụ, đồng thời chỉ có 3 đặc trưng thô nên không đủ phân tách ranh giới.
