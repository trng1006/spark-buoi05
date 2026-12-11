# Bài tập 1. Đọc dữ liệu và đánh giá dữ liệu thiếu

## 1. Yêu cầu
- Đọc tệp `amazon_metadata.csv` ở chế độ `local[*]`, in lược đồ bằng `printSchema()`, đếm số dòng trước và sau `na.drop()`, tính phần trăm dòng bị loại và nhận xét.

## 2. Cách làm
- Chạy `BT01/bt01.py` đọc `/opt/spark/data/amazon_metadata.csv` với `header=True, inferSchema=True`, đếm tổng bản ghi trước và sau `select('price','salesRank','brand','categories').na.drop()`.

## 3. Kết quả
- **Lược đồ suy diễn (`printSchema()`):** `price: double`, `salesRank: integer`, `brand: string`, `categories: string`.

| Chỉ tiêu | Giá trị đo được |
|---|---|
| Số bản ghi gốc trong `meta_Musical_Instruments.json.gz` | **120.310** |
| Số dòng trong `amazon_metadata.csv` (trước `na.drop()`) | **59.365** |
| Số dòng sau `na.drop()` | **59.365** |
| Số dòng bị loại tại bước `na.drop()` | **0 (0.0000%)** |
| Số dòng bị lọc từ JSON gốc bởi `prepare_amazon.py` | **60.945 (50.66%)** |

![Minh chứng BT01: printSchema() và thống kê dòng trước/sau na.drop()](bt01_1.png)

*Minh chứng BT01: printSchema() và thống kê dòng trước/sau na.drop()*

## 4. Nhận xét ngắn
- `na.drop()` loại 0 dòng vì `prepare_amazon.py` đã lọc trước toàn bộ bản ghi thiếu bất kỳ trường nào trong 4 trường (loại **50.66%** bản ghi gốc, chủ yếu do thiếu `price`).
- Việc lọc sớm giúp CSV sạch và suy diễn đúng kiểu số, nhưng làm mất hơn nửa tập dữ liệu và có thể gây thiên lệch mẫu nếu sản phẩm thiếu giá tập trung ở nhóm hàng đặc thù (được kiểm chứng ở BT22).
