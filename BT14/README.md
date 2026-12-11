# Bài tập 14. Mức độ quan trọng của đặc trưng

## 1. Yêu cầu
- In `model_rf.featureImportances` đối chiếu với `(price, salesRank, brandIndex)`, loại lần lượt từng đặc trưng để đo sự thay đổi Accuracy; thảo luận nhược điểm của `brandIndex` và đề xuất phương án thay thế.

## 2. Cách làm
- Chạy `BT14/bt14.py` trích xuất `featureImportances` của Random Forest 20 cây và chạy 3 lần huấn luyện bỏ lần lượt từng đặc trưng.

## 3. Kết quả
| Đặc trưng | Độ quan trọng (`featureImportances`) | Tỷ trọng (%) |
|---|---|---|
| `price` | `0.316294` | **31.63%** |
| `salesRank` | `0.011146` | **1.11%** |
| `brandIndex` | `0.672560` | **67.26%** |

**Thực nghiệm loại bỏ lần lượt từng đặc trưng (Ablation Study):**

| Tập đặc trưng giữ lại | Đặc trưng bị loại | Accuracy | Chênh lệch (`Delta`) |
|---|---|---|---|
| `price + salesRank + brandIndex` | `Khong loai` | **0.5076** | `0.0000` |
| `salesRank + brandIndex` | `price` | **0.5324** | `+0.0248` |
| `price + brandIndex` | `salesRank` | **0.5269** | `+0.0193` |
| `price + salesRank` | `brandIndex` | **0.4979** | `-0.0098` |

![Minh chứng BT14: featureImportances và bảng thực nghiệm loại bỏ từng đặc trưng](bt14_1.png)

*Minh chứng BT14: featureImportances và bảng thực nghiệm loại bỏ từng đặc trưng*

## 4. Nhận xét ngắn
- `brandIndex` chiếm tỷ trọng quan trọng áp đảo (**67.26%**) trong `featureImportances`, theo sau là `price` (**31.63%**) còn `salesRank` gần như không đóng góp (**1.11%**). Khi loại bỏ `brandIndex`, Accuracy sụt xuống `0.4979` (`-0.98` điểm %); thú vị là khi bỏ `price` hoặc `salesRank` khỏi tập đặc trưng (chỉ giữ 2 đặc trưng còn lại cùng `brandIndex`), Accuracy tăng lên `0.5324` / `0.5269` vì cơ chế chọn ngẫu nhiên tập con đặc trưng của Random Forest (`featureSubsetStrategy='auto'`) tăng xác suất chọn trúng đặc trưng mạnh nhất `brandIndex` ở các nút gần gốc.
- **Rủi ro của `brandIndex`:** Trong mô hình tuyến tính (`LogisticRegression`), `brandIndex` bị hiểu sai là đại lượng có thứ tự (`brand 900 > brand 3`); còn trong mô hình cây, `brandIndex` có tới 5.111 mức khiến `maxBins` phình to, cây dễ quá khớp vào các thương hiệu hiếm chỉ có 1–2 sản phẩm.
- **Phương án thay thế:** Gom các thương hiệu hiếm (ví dụ xuất hiện `< 10` lần) thành nhóm `'other'` rồi áp dụng **`OneHotEncoder`** (đã chứng minh tăng Accuracy Logistic Regression lên **0.7611** ở Mục C.3(5)), hoặc dùng Target Encoding có làm mượt (fit trong fold).
