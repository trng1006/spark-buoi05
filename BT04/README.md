# Bài tập 4. Giảm số lớp

## 1. Yêu cầu
- Giữ lại 5 giá trị `categories` phổ biến nhất (`isin`), tạo lại nhãn, chia lại train/test (`seed=42`) và chạy lại Decision Tree; so sánh accuracy với trường hợp đủ 23 lớp.

## 2. Cách làm
- Chạy `BT04/bt04.py` lọc 5 lớp phổ biến nhất (`Instrument Accessories`, `Live Sound & Stage`, `Drums & Percussion`, `Microphones & Accessories`, `Studio Recording Equipment`), fit lại `Pipeline` tiền xử lý trên tập train mới và đánh giá Decision Tree.

## 3. Kết quả
| Cấu hình bài toán | Số lớp | Tổng số mẫu | Decision Tree Accuracy | Chênh lệch |
|---|---|---|---|---|
| Toàn bộ tập dữ liệu | 23 | 59.365 | **0.5080** | Cơ sở |
| Giữ Top 5 danh mục phổ biến nhất | 5 | 45.778 | **0.6623** (F1 = 0.5724) | **+15.43 điểm %** |

![Minh chứng BT04: So sánh Decision Tree trên 23 lớp và Top 5 lớp](bt04_1.png)

*Minh chứng BT04: So sánh Decision Tree trên 23 lớp và Top 5 lớp*

## 4. Nhận xét ngắn
- Giảm từ 23 xuống 5 lớp làm Accuracy tăng mạnh **+15.43 điểm %** (lên `0.6623`) vì không gian nhãn gọn hơn, loại bỏ 18 lớp ít mẫu dễ gây nhiễu và tỷ trọng lớp đa số `Instrument Accessories` tăng lên ~63.8% trong tập con 5 lớp.
- Tuy nhiên tăng Accuracy do rút gọn bài toán không đồng nghĩa mô hình tốt hơn về bản chất — khi so sánh mô hình phải giữ cùng tập nhãn.
