# Bài tập 19. Câu hỏi lý thuyết

## 1. Yêu cầu
- Trả lời ngắn gọn, đầy đủ (khoảng nửa trang mỗi câu) cho 3 câu hỏi lý thuyết: (a) vai trò của `StringIndexer`, `VectorAssembler`, `Pipeline`; (b) vì sao Accuracy không đủ khi lớp mất cân bằng; (c) khác nhau giữa chế độ `local[*]` và chế độ cluster.

## 2. Cách làm
- Tổng hợp cơ sở lý thuyết Spark MLlib gắn trực tiếp với bằng chứng thực nghiệm đã đo được trong Buổi 05 (`BT03`, `BT06`, `BT11`, `BT15`, `BT21`).

## 3. Kết quả
### (a) Vai trò của `StringIndexer`, `VectorAssembler` và `Pipeline` trong Spark ML
- **`StringIndexer` (Estimator → Transformer):** Mã hóa cột chuỗi phân loại (như `categories`, `brand`) thành các chỉ số số thực (`0.0, 1.0, ...`) theo thứ tự tần suất xuất hiện giảm dần mặc định (giá trị phổ biến nhất mang chỉ số `0.0`). Ngoài ra `StringIndexer` còn gắn siêu dữ liệu (metadata) danh mục lên cột đầu ra để các mô hình cây nhận diện biến phân loại, đồng thời cung cấp tham số `handleInvalid` (`keep`/`skip`/`error`) để xử lý an toàn các giá trị lạ ở tập test.
- **`VectorAssembler` (Transformer):** Các thuật toán trong Spark MLlib không nhận trực tiếp nhiều cột rời rạc mà yêu cầu duy nhất một cột vector (`ml.linalg.Vector`). `VectorAssembler` ghép nhiều cột số và/hoặc vector thưa (ví dụ `[price, salesRank, brandIndex]` hoặc `[numZ, brandVec]`) thành một vector đặc trưng thống nhất (`features`), tự động tối ưu chọn biểu diễn dense hay sparse để tiết kiệm bộ nhớ.
- **`Pipeline` (Estimator → `PipelineModel`):** Đóng gói chuỗi các bước tiền xử lý (`Transformer`/`Estimator`) và mô hình học máy thành một quy trình thống nhất. Vai trò sống còn của `Pipeline` là đảm bảo **tính nhất quán và chống rò rỉ dữ liệu (data leakage)**: mọi tham số học từ dữ liệu (bảng ánh xạ `StringIndexer`, trung bình/độ lệch chuẩn `StandardScaler`, trung vị `Imputer`) chỉ được `.fit()` duy nhất trên tập `train`, sau đó áp dụng y hệt qua `.transform()` cho `test` và dữ liệu sản xuất (production), đồng thời cho phép lưu/nạp toàn bộ quy trình cùng một chỗ.

### (b) Vì sao Accuracy không đủ để đánh giá khi các lớp mất cân bằng
- Accuracy chỉ đo tỷ lệ dự đoán đúng trên tổng số mẫu (`(TP+TN)/N`), tức là coi trọng lượng mọi mẫu như nhau. Khi một lớp đa số chiếm tỷ trọng áp đảo (như trong tập Amazon `Musical_Instruments` của BT03, riêng lớp `Instrument Accessories` chiếm **49.23%** trong tổng số 23 lớp), một mô hình ngây thơ luôn đoán lớp đa số cũng tự động đạt Accuracy ~49.2% mà hoàn toàn không phân biệt được 22 lớp còn lại.
- Thực nghiệm BT06 & BT07 chứng minh trực tiếp điều này: Decision Tree đạt Accuracy **0.5080** nhưng **F1 chỉ 0.3649**, vì phần lớn mẫu thuộc các lớp nhỏ (`Live Sound & Stage`, `Drums`, `Guitars`...) đều bị đoán nhầm về lớp đa số `0`. Tương tự ở BT21, khi gắn trọng số lớp, Macro Recall tăng mạnh từ **0.4044 → 0.6036** (nhận diện đủ **23/23 lớp** thay vì 20/23) dù Accuracy tổng giảm.
- Do đó, với dữ liệu mất cân bằng bắt buộc phải đánh giá đồng thời **F1-score (weighted và macro)**, **Precision/Recall theo từng lớp**, **Ma trận nhầm lẫn** và **AUC-ROC / PR-AUC** (cho bài toán nhị phân).

### (c) Khác nhau giữa chế độ `local[*]` và chế độ cluster khi chạy cùng một chương trình
| Tiêu chí | Chế độ `local[*]` | Chế độ Cluster (`spark://master:7077` / YARN) |
|---|---|---|
| Kiến trúc tiến trình | Driver và Executor chạy chung trong **1 JVM duy nhất** trên máy cục bộ, dùng nhiều luồng CPU (`*`) | Driver chạy riêng, Master/ResourceManager điều phối nhiều **Executor JVM độc lập** trên các Worker node |
| Truyền dữ liệu & Shuffle | Đọc tệp trực tiếp từ đĩa cục bộ; shuffle diễn ra trong RAM/đĩa cùng máy, không qua mạng | Tệp dữ liệu phải đồng bộ trên mọi node (hoặc đặt trên HDFS); shuffle và broadcast đi qua mạng TCP |
| Chi phí khởi động (Overhead) | Rất nhỏ (~1–3 giây) | Lớn hơn (cấp phát container/executor, gửi task binary, heartbeat) |
| Giới hạn mở rộng & chịu lỗi | Giới hạn bởi RAM/CPU 1 máy; không có chịu lỗi phân tán | Mở rộng ngang theo số Worker, tách biệt bộ nhớ executor, tự chạy lại task khi 1 node lỗi |
| Phù hợp sử dụng | Phát triển, gỡ lỗi, dữ liệu nhỏ–vừa (như `amazon_metadata.csv` 2,7 MB) | Huấn luyện phân tán trên dữ liệu lớn vượt bộ nhớ 1 máy hoặc tác vụ tính toán nặng |

## 4. Nhận xét ngắn
- Ba câu hỏi lý thuyết gắn kết trực tiếp với toàn bộ kết quả thực nghiệm đo được trong buổi học (chống rò rỉ dữ liệu ở BT11, bất cập của Accuracy ở BT06/BT07/BT21, và overhead phân tán ở BT15).
