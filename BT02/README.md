# Bài tập 2. Thống kê mô tả

## 1. Yêu cầu
- Tính thống kê mô tả cho `price` và `salesRank` bằng `df.describe().show()` và `df.summary().show()`; kiểm tra các giá trị bất thường (âm, bằng 0, quá lớn).

## 2. Cách làm
- Chạy `BT02/bt02.py` gọi `describe()`, `summary()` và đếm trực tiếp các ngưỡng bất thường (`price < 0`, `price == 0`, `price > 10000`, `salesRank <= 0`, `salesRank > 1000000`).

## 3. Kết quả
| Chỉ số | `price` (USD) | `salesRank` |
|---|---|---|
| Count | 59.365 | 59.365 |
| Mean | **50.75** | **146.935,79** |
| Stddev | **173.35** | **266.796,45** |
| Min | 0.01 | 1 |
| 25% (Q1) | 7.43 | 41.103 |
| 50% (Median) | **16.99** | **99.147** |
| 75% (Q3) | 49.99 | 191.026 |
| Max | **15.719,00** | **11.112.110** |
| Bất thường | `<0`: 0; `=0`: 0; `>10.000`: **2** | `<=0`: 0; `>1.000.000`: **389** |

![Minh chứng BT02: Kết quả describe(), summary() và kiểm tra giá trị bất thường](bt02_1.png)

*Minh chứng BT02: Kết quả describe(), summary() và kiểm tra giá trị bất thường*

## 4. Nhận xét ngắn
- Cả hai cột không có giá trị âm hay bằng 0 nhưng đều **lệch phải rất mạnh**: `mean` của `price` (50.75) gấp ~3 lần trung vị (16.99), và tồn tại 2 sản phẩm có giá trên 10.000 USD (tối đa 15.719 USD — nhạc cụ chuyên nghiệp/piano cao cấp).
- Thang đo chênh lệch rất lớn giữa `price` (~10¹–10⁴) và `salesRank` (~10⁵–10⁷), giải thích vì sao các mô hình tuyến tính cần chuẩn hóa trước khi huấn luyện.
