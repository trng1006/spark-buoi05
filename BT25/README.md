# Bài tập 25. Báo cáo tổng hợp (3–4 trang)

## 1. Yêu cầu
- Viết báo cáo tổng hợp dài 3–4 trang gồm: mô tả dữ liệu, tiền xử lý, các mô hình, kết quả (bảng & biểu đồ), phân tích tối thiểu 5 hạn chế bắt buộc và đề xuất ít nhất 2 hướng cải tiến.

## 2. Cách làm
- Tổng hợp toàn bộ bằng chứng định lượng và biểu đồ thực nghiệm đo được từ Mục C và BT01–BT24 trên bộ dữ liệu thật Amazon `Musical_Instruments`.

## 3. Kết quả
### 1. Mô tả dữ liệu
- **Nguồn dữ liệu:** Bộ dữ liệu công khai *Amazon Product Metadata 2018* (Jianmo Ni, UCSD McAuley Lab), danh mục **`Musical_Instruments`** (`meta_Musical_Instruments.json.gz`, dung lượng nén 165 MB, tổng **120.310** bản ghi JSON thô).
- **Đặc điểm sau làm phẳng (`prepare_amazon.py`):** Giữ 4 trường cốt lõi gồm 2 đặc trưng số (`price: double`, `salesRank: integer`), 1 đặc trưng phân loại (`brand: string` với **5.700** thương hiệu riêng biệt) và 1 nhãn phân loại cấp 2 (`categories: string` gồm **23** danh mục). Sau lọc thiếu thu được **59.365** bản ghi sạch (53.35% so với 111.278 bản ghi có đủ thương hiệu và danh mục).
- **Phân bố và bất thường:** Cả `price` (trung vị **16.99 USD**, trung bình **50.75 USD**, tối đa **15.719 USD**) và `salesRank` (trung vị **99.147**, tối đa **11.112.110**) đều lệch phải rất mạnh. Nhãn phân loại mất cân bằng sâu sắc: riêng `Instrument Accessories` chiếm **49.23%** (29.226 mẫu), trong khi các lớp đứng sau giảm nhanh (`Live Sound & Stage` 8.79%, `Drums & Percussion` 7.80%, các lớp đuôi < 0.2%).

### 2. Quy trình tiền xử lý và nguyên tắc chống rò rỉ
- **Tách tập trước khi học tham số:** Toàn bộ thực nghiệm chia `randomSplit([0.8, 0.2], seed=42)` thành **47.376** mẫu train và **11.989** mẫu test **trước** mọi bước tiền xử lý.
- **Hai nhánh Pipeline tiền xử lý đã kiểm chứng:**
  1. *Nhánh cơ bản (cho mô hình cây):* `StringIndexer(categories → label, handleInvalid='skip')` → `StringIndexer(brand → brandIndex, handleInvalid='keep')` → `VectorAssembler([price, salesRank, brandIndex])`, đặt `maxBins = 5.111` (≥ số thương hiệu train + 1).
  2. *Nhánh chuẩn hóa + One-Hot (cho mô hình tuyến tính):* tách riêng cột số `[price, salesRank]` đi qua `StandardScaler(withMean=True, withStd=True)` (Z-score đúng nghĩa trên vector dày) và mã hóa `brandIndex` qua `OneHotEncoder`, sau đó ghép lại thành vector đặc trưng thưa.
- Ngoài ra, buổi thực hành đã khảo sát đối chứng xử lý thiếu dữ liệu bằng `Imputer(strategy='median')` (BT22), xử lý mất cân bằng bằng `weightCol='w'` (BT21) và đo trực tiếp hậu quả rò rỉ dữ liệu khi fit trước khi chia (BT11).

### 3. Các mô hình và kết quả thực nghiệm tổng hợp
Các mô hình được huấn luyện và kiểm chứng đồng thời trên chế độ `local[*]` và cụm Spark Standalone 3 máy Ubuntu (`spark-master`, `spark-worker1`, `spark-worker2`, tổng 4 cores, 2 GiB/executor):

| Nhóm bài toán / Mô hình | Tiền xử lý / Cấu hình | Accuracy | F1 (weighted) | Ghi chú nổi bật |
|---|---|---|---|---|
| Decision Tree (23 lớp) | `brandIndex` số nguyên, `maxDepth=5` | 0.5080 | 0.3649 | `maxDepth=10` tăng lên **0.6027** (BT05) |
| Random Forest (23 lớp) | 20 cây (`maxBins=5111`) | 0.5107 | 0.3632 | Tăng lên 100 cây chỉ đạt 0.5121, tốn 213s (BT16) |
| Logistic Regression (raw) | `brandIndex` số nguyên, chưa chuẩn hóa | 0.4965 | 0.3376 | Hiểu sai `brandIndex` là đại lượng liên tục |
| **Logistic Regression (Z+OHE)** | **Z-score + `OneHotEncoder(brand)`** | **0.7611** | **0.7449** | **Tăng +26.46 điểm % Accuracy, chỉ mất 9.62s** |
| LR (Z+OHE + `weightCol='w'`) | Trọng số lớp nghịch đảo tần suất | 0.5525 | 0.6100 | Macro Recall nhảy **0.4044 → 0.6036**, đủ **23/23 lớp** |
| GBTClassifier (23 lớp) | Nhãn nhiều lớp | `NULL` | `NULL` | Lỗi `Labels MUST be in {0, 1}` (chỉ hỗ trợ nhị phân) |
| **GBTClassifier (nhị phân BT12)** | Dự đoán `price >= 16.95` (bỏ `price`) | **0.7432** | **0.7424** | **AUC = 0.7882** — vượt trội cả DT, RF, LR |
| Cụm 2 Worker vs `local[*]` (BT15) | RF 50 cây, 3 lần lặp (`train.cache()`) | 0.5087 | 0.3605 | Cluster `80.92s` fit vs Local `100.52s` (-19.5%) |

*(Xem biểu đồ trực quan đối chiếu các mô hình tại `BT18/bt18_1.png`, đánh đổi Local vs Cluster tại `BT15/bt15_2.png` và khoảng dao động 5 seed tại `BT24/bt24_2.png`.)*

### 4. Phân tích các hạn chế của nghiên cứu hiện tại
1. **Số lượng đặc trưng quá ít (chỉ 3 đặc trưng):** Dữ liệu chỉ khai thác `price`, `salesRank` và `brand`, bỏ qua toàn bộ thông tin ngữ nghĩa giàu giá trị nhất của trang sản phẩm như tiêu đề (`title`), mô tả (`description`) hay danh sách tính năng (`feature`). Hệ quả là ngay cả mô hình hồi quy giá ở BT23 chỉ đạt `R² = 0.0058` và Decision Tree độ sâu 5 khó phân tách các danh mục có cùng khoảng giá.
2. **Nhãn nhiều lớp (23 lớp) và mất cân bằng nghiêm trọng:** Gần một nửa tập dữ liệu dồn vào duy nhất lớp `Instrument Accessories` (49.23%), khiến các mô hình tối ưu độ chính xác tổng thể bỏ rơi các lớp đuôi (3/23 lớp có recall = 0 ở mô hình không trọng số; F1 thấp hơn Accuracy ~14.5 điểm % ở các mô hình cây).
3. **Cách mã hóa thương hiệu (`brandIndex`) có lực lượng quá lớn (5.700 thương hiệu):** Gán chỉ số số nguyên trực tiếp làm méo hoàn toàn mô hình tuyến tính; với mô hình cây, `maxBins = 5.111` làm kích thước task binary phình lên ~2.4 MB và thời gian huấn luyện tăng mạnh (RF 100 cây mất 213 giây, CrossValidator mất hàng chục phút), đồng thời nhiều thương hiệu hiếm chỉ xuất hiện 1–2 lần gây quá khớp nặng (thể hiện cực đoan ở `RandomForestRegressor` BT23 với `R² = -27.92`).
4. **Nguy cơ rò rỉ thông tin (Data Leakage):** Nếu thực hiện `StringIndexer`, `StandardScaler`, `Imputer` hay tính trung vị phân ngưỡng (`approxQuantile`) trên toàn bộ `df` trước khi `randomSplit`, thông tin phân bố của tập test sẽ rò rỉ sang tập train (được kiểm chứng định lượng ở BT11). Tương tự ở BT12, giữ lại cột dùng tạo nhãn (`price`) sẽ phá hỏng hoàn toàn ý nghĩa đánh giá.
5. **Không thể suy rộng từ một tập dữ liệu sang các bộ dữ liệu khác:** Mọi kết luận hiện tại (ví dụ LR + One-Hot vượt trội RF, cụm 2 Worker nhanh hơn local ~13–19% ở 59.365 dòng) chỉ đúng trên danh mục `Musical_Instruments` với cấu trúc 3 đặc trưng này. Ở danh mục khác (như `Books` hay `Electronics` có hàng triệu sản phẩm, ít ràng buộc thương hiệu–danh mục hơn hoặc nhiều đặc trưng phi tuyến), thứ hạng mô hình và điểm hòa vốn giữa `local[*]` và `cluster` có thể đảo ngược hoàn toàn.

### 5. Đề xuất hướng cải tiến
1. **Bổ sung đặc trưng văn bản (NLP Pipeline trên Spark MLlib):** Khai thác cột `title` và `description` từ JSON gốc bằng chuỗi `Tokenizer` → `StopWordsRemover` → `HashingTF` / `CountVectorizer` → `IDF` (TF-IDF) ngay trong Spark ML `Pipeline`. Tên sản phẩm (ví dụ *"Acoustic Guitar Strings"*, *"Condenser Microphone"*, *"Drumsticks"*) mang tín hiệu phân loại trực tiếp gấp nhiều lần `salesRank`.
2. **Gom nhóm thương hiệu hiếm kết hợp biểu diễn hiện đại & tinh chỉnh trọng số mềm:** Gom các thương hiệu có tần suất `< 10` vào nhóm `"other"` để giảm chiều One-Hot/maxBins xuống còn vài trăm nhóm (giảm mạnh thời gian huấn luyện và chống overfitting), kết hợp trọng số lớp làm dịu (`w_c = (N / (K·N_c))^0.5`) và biến đổi `log1p(price)`, `log1p(salesRank)` để giảm tác động ngoại lai lệch phải.
3. **Đánh giá thống kê chặt chẽ hơn & thử nghiệm mô hình đa lớp nâng cao:** Áp dụng phân tầng khi chia dữ liệu (`stratified split` để bảo đảm mọi lớp hiếm đều có mặt ở cả train và test), chạy k-fold Cross-Validation phân tầng kèm kiểm định ghép cặp, và tích hợp thư viện tăng cường cây đa lớp phân tán trên Spark (như `LightGBM on Spark / SynapseML` hoặc `XGBoost4J-Spark`) để khắc phục giới hạn nhị phân của `GBTClassifier`.

## 4. Nhận xét ngắn
- Báo cáo tổng hợp đã bao quát đầy đủ bức tranh từ dữ liệu thô, kỹ thuật tiền xử lý chống rò rỉ, so sánh định lượng mô hình/kiến trúc cụm cho tới 5 hạn chế cốt lõi và 3 hướng cải tiến khả thi trực tiếp trên Spark MLlib.
