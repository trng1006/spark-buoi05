# Bài tập 21. Xử lý mất cân bằng lớp

## 1. Yêu cầu
- Tính trọng số lớp theo công thức `w = tổng số mẫu / (số lớp × số mẫu của lớp)`, truyền `weightCol='w'` cho `LogisticRegression`; so sánh `f1`, `weightedRecall` trước/sau và nhận xét tác động lên các lớp ít mẫu.

## 2. Cách làm
- Chạy `BT21/bt21.py` tính trọng số `w` **chỉ trên tập train** (`N = 47.376`, `K = 23`, `w` dao động từ `0.088` cho lớp đa số tới `171.65` cho lớp hiếm nhất), áp dụng trên Pipeline Z-score + One-Hot của Logistic Regression và tính thêm **Macro Recall** + số lớp được nhận diện.

## 3. Kết quả
| Cấu hình `LogisticRegression` | Accuracy | F1 (weighted) | Weighted Precision | Weighted Recall | **Macro Recall** | **Số lớp nhận diện (>0%)** |
|---|---|---|---|---|---|---|
| Không dùng trọng số | **0.7611** | **0.7449** | **0.7457** | **0.7611** | 0.4044 | 20 / 23 lớp |
| Có trọng số (`weightCol='w'`) | 0.5525 | 0.6100 | 0.7223 | 0.5525 | **0.6036 (+19.92 điểm %)** | **23 / 23 lớp (100%)** |

![Minh chứng BT21: So sánh Logistic Regression trước và sau weightCol='w'](bt21_1.png)

*Minh chứng BT21: So sánh Logistic Regression trước và sau weightCol='w'*

## 4. Nhận xét ngắn
- Dùng trọng số nghịch đảo tần suất làm **Macro Recall tăng nhảy vọt gần +20 điểm % (`0.4044 → 0.6036`)** và mô hình nhận diện được **đủ 100% (23/23) danh mục** (trước đó 3 lớp đuôi bị bỏ sót hoàn toàn với recall = 0).
- Đổi lại, `weightedRecall` (= Accuracy) giảm từ `0.7611 → 0.5525` và `weighted F1` giảm từ `0.7449 → 0.6100` vì trọng số rất lớn (`~171×`) ở các lớp cực hiếm đẩy một phần mẫu lớp đa số bị đoán sang lớp hiếm. Trong thực tế có thể làm dịu trọng số bằng căn bậc hai (`sqrt(w)`) để cân bằng giữa Macro Recall và Weighted F1.
