# Bài tập 3. Phân bố lớp

## 1. Yêu cầu
- Đếm số giá trị khác nhau của `categories` và `brand`; liệt kê 10 danh mục phổ biến nhất và nhận xét mức độ mất cân bằng lớp.

## 2. Cách làm
- Chạy `BT03/bt03.py` đếm `distinct()` của hai cột và nhóm `groupBy('categories').count().orderBy(desc('count'))`.

## 3. Kết quả
- Tổng số danh mục (`categories`): **23 lớp** | Tổng số thương hiệu (`brand`): **5.700 thương hiệu**.

| Hạng | Danh mục (`categories`) | Số lượng | Tỷ lệ (%) |
|---|---|---|---|
| 1 | `Instrument Accessories` | **29.226** | **49.23%** |
| 2 | `Live Sound & Stage` | 5.221 | 8.79% |
| 3 | `Drums & Percussion` | 4.632 | 7.80% |
| 4 | `Microphones & Accessories` | 3.538 | 5.96% |
| 5 | `Studio Recording Equipment` | 3.161 | 5.32% |
| 6 | `Guitars` | 2.910 | 4.90% |
| 7 | `Amplifiers & Effects` | 2.403 | 4.05% |
| 8 | `Electronic Music, DJ & Karaoke` | 1.887 | 3.18% |
| 9 | `Wind & Woodwind Instruments` | 1.619 | 2.73% |
| 10 | `Band & Orchestra` | 1.328 | 2.24% |

![Minh chứng BT03: Phân bố Top 10 danh mục và số giá trị distinct](bt03_1.png)

*Minh chứng BT03: Phân bố Top 10 danh mục và số giá trị distinct*

## 4. Nhận xét ngắn
- Dữ liệu **mất cân bằng lớp nghiêm trọng**: riêng lớp đa số `Instrument Accessories` chiếm tới **49.23%** toàn bộ 59.365 sản phẩm (gấp 5.6 lần lớp đứng thứ 2 và hàng trăm lần các lớp đuôi).
- Hệ quả trực tiếp: một mô hình chỉ đoán lớp đa số cũng đạt Accuracy ~49.2%, nên phải theo dõi thêm F1 và Macro Recall.
