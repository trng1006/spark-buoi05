# Bài tập 22. Điền giá trị khuyết

## 1. Yêu cầu
- Ép kiểu `price`, `salesRank` sang `double`, dùng `Imputer(strategy='median')` điền giá trị khuyết (giữ các bản ghi thiếu `price`/`salesRank` trong `prepare_amazon.py`, loại dòng thiếu nhãn); so sánh số dòng giữ lại, Accuracy, ưu/nhược điểm và nêu giả định cơ chế thiếu dữ liệu.

## 2. Cách làm
- Chạy `BT22/bt22.py` trên `amazon_metadata_missing.csv` (**111.278** bản ghi đủ `brand` & `categories`, trong đó thiếu **51.755** giá trị `price` [46.5%] và **855** giá trị `salesRank` [0.77%]). `Imputer` chỉ được `.fit()` trên tập `train` (trung vị học được: `price = 16.99`, `salesRank = 169.555`).

## 3. Kết quả
| Phương pháp xử lý thiếu | Số dòng giữ lại | Tỷ lệ giữ lại | Accuracy (RF 20 cây) | F1 (weighted) |
|---|---|---|---|---|
| `na.drop()` (loại bỏ dòng thiếu) | 59.365 | 53.35% | **0.5145** | **0.3724** |
| `Imputer(strategy='median')` | **111.278** | **100.00%** | 0.4353 | 0.2912 |

![Minh chứng BT22: So sánh na.drop() và Imputer(strategy='median')](bt22_1.png)

*Minh chứng BT22: So sánh na.drop() và Imputer(strategy='median')*

## 4. Nhận xét ngắn
- **Ưu / nhược điểm:** `Imputer` cứu lại gần gấp đôi dữ liệu (+51.913 bản ghi), hữu ích cho mô hình học được thêm hàng nghìn thương hiệu ở các sản phẩm thiếu giá; tuy nhiên Accuracy giảm **−7.92 điểm %** (`0.5145 → 0.4353`) vì điền cố định 1 giá trị `16.99 USD` cho tới **46.5%** dữ liệu tạo ra một đỉnh giả khổng lồ làm nhòe ranh giới phân tách giá giữa các danh mục.
- **Giả định cơ chế thiếu dữ liệu:** Điền trung vị đơn biến giả định dữ liệu thiếu hoàn toàn ngẫu nhiên (**MCAR** – Missing Completely At Random). Trên Amazon, sản phẩm không hiển thị giá thường thuộc nhóm ngừng kinh doanh, bán qua bên thứ ba hoặc thiết bị chuyên dụng đắt tiền (**MAR / MNAR**), do đó điền trung vị toàn cục gây méo phân bố; cách cải thiện tốt hơn là điền theo nhóm hoặc thêm cột cờ nhị phân `is_price_missing`.
