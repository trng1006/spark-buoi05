# BÁO CÁO THỰC HÀNH BUỔI 05

**Họ và tên:** Trần Bảo Nguyên — **MSSV:** `2001230587`

**Chủ đề:** Phân tích và phân loại sản phẩm từ bộ dữ liệu Amazon Product Metadata với Apache Spark MLlib

**Cấu trúc nộp bài:** `2001230587_TranBaoNguyen_Buoi05/` (gồm `amazon_lab/` [Notebook đã thực thi + `app.py`], đầy đủ `BT01/`..`BT25/`, ảnh minh chứng thật, `baocao.md` và `baocao.docx`)

**Môi trường kiểm chứng thực tế:** Cụm Spark Standalone 3 máy Ubuntu 22.04 (`spark-master`, `spark-worker1`, `spark-worker2`; `SPARK_WORKER_CORES=2`, `SPARK_WORKER_MEMORY=3g`), OpenJDK 11, Python 3.10, Apache Spark / PySpark `3.5.3` chạy thực nghiệm tự động trên GitHub Actions (`trng1006/spark-buoi05`), bộ dữ liệu thật UCSD Amazon 2018 `Musical_Instruments` (`59.365` bản ghi sạch / `111.278` bản ghi cho BT22).

---

# Thực hành chính (Mục C) – Cụm Spark MLlib, 4 mô hình phân loại & Pipeline Z-score + One-Hot

## 1. Yêu cầu
- Dựng cụm Spark Standalone 3 máy Ubuntu 22.04 (`spark-master`, `spark-worker1`, `spark-worker2`; mỗi worker `SPARK_WORKER_CORES=2`, `SPARK_WORKER_MEMORY=3g`).
- Tải bộ dữ liệu Amazon Product Metadata (UCSD 2018 – `meta_Musical_Instruments.json.gz`, 120.310 bản ghi gốc) và chuyển sang CSV phẳng `amazon_metadata.csv` bằng `prepare_amazon.py`.
- Chạy Jupyter Notebook `buoi05_mllib_cluster.ipynb` trên `spark://spark-master:7077`: chia train/test 80/20 (`seed=42`) **trước khi fit Pipeline**, huấn luyện 4 mô hình (Decision Tree, Random Forest, Logistic Regression, GBT) và Pipeline mở rộng Z-score + One-Hot cho Logistic Regression; đồng thời chạy chương trình local `app.py`.

## 2. Cách làm
- Chuyển đổi dữ liệu thật bằng `data/prepare_amazon.py` (làm sạch ký tự xuống dòng/HTML trong `brand`/`categories`), thu được **59.365** bản ghi đầy đủ (2,7 MB) đồng bộ tại `/opt/spark/data/amazon_metadata.csv` trên cả 3 node.
- Thực thi tự động Notebook `amazon_lab/buoi05_mllib_cluster.ipynb` qua `jupyter nbconvert --execute` kết nối tới `spark://spark-master:7077` (`spark.executor.memory=2g`) và chạy `amazon_lab/app.py` qua `spark-submit --master 'local[*]'`.

## 3. Kết quả
- **Kiểm tra tiến trình cụm (`jps`):** `spark-master` chạy `Master`, `spark-worker1` và `spark-worker2` đều chạy `Worker`, tệp `amazon_metadata.csv` (2,7 MB) hiện diện đồng nhất trên cả 3 node.
- **Tập dữ liệu sau chia (`seed=42`):** Train = **47.376** dòng, Test = **11.989** dòng, `numClasses = 23`, `maxBins = 5.111`.

| Mô hình | Tiền xử lý | Accuracy | F1 (weighted) | Thời gian (s) | Ghi chú |
|---|---|---|---|---|---|
| Decision Tree | `brandIndex` số nguyên | **0.5080** | 0.3649 | 5.60 | Cây đơn, `maxBins=5111` |
| Random Forest (20 cây) | `brandIndex` số nguyên | **0.5107** | 0.3632 | 34.32 | Cao hơn DT nhẹ trên đặc trưng thô |
| Logistic Regression (raw) | `brandIndex` số nguyên, chưa chuẩn hóa | **0.4965** | 0.3376 | 3.17 | Thấp nhất do hiểu nhầm `brandIndex` là biến số |
| Gradient Boosted Trees | `brandIndex` số nguyên | `NULL` | `NULL` | — | Báo lỗi: `Labels MUST be in {0, 1}, but got 8.0` |
| **Logistic Regression (Z-score + One-Hot)** | `StandardScaler(withMean=True)` + `OneHotEncoder(brandIndex)` | **0.7611** | **0.7449** | 9.62 | **Tăng +26.46 điểm % Accuracy và +40.73 điểm % F1** |

![Minh chứng Cụm Spark 3 node (jps & phân phối amazon_metadata.csv)](amazon_lab/thuchanh_cluster_setup.png)

*Minh chứng Cụm Spark 3 node (jps & phân phối amazon_metadata.csv)*

![Minh chứng Thực thi Notebook Mục C.3 trên cụm spark://spark-master:7077](amazon_lab/thuchanh_notebook.png)

*Minh chứng Thực thi Notebook Mục C.3 trên cụm spark://spark-master:7077*

## 4. Nhận xét ngắn
- Việc chuẩn hóa Z-score (`withMean=True, withStd=True`) cho 2 biến số kết hợp mã hóa One-Hot cho `brand` đã giúp Logistic Regression nhảy vọt từ **0.4965 → 0.7611** (F1 từ **0.3376 → 0.7449**), vượt xa cả Decision Tree và Random Forest dùng `brandIndex` thô.
- `GBTClassifier` trong Spark MLlib chỉ hỗ trợ phân loại nhị phân (`{0, 1}`), nên ném lỗi đúng như lý thuyết trên bài toán 23 danh mục (được giải quyết bằng bài toán nhị phân ở BT12).

---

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

![Minh chứng BT01: printSchema() và thống kê dòng trước/sau na.drop()](BT01/bt01_1.png)

*Minh chứng BT01: printSchema() và thống kê dòng trước/sau na.drop()*

## 4. Nhận xét ngắn
- `na.drop()` loại 0 dòng vì `prepare_amazon.py` đã lọc trước toàn bộ bản ghi thiếu bất kỳ trường nào trong 4 trường (loại **50.66%** bản ghi gốc, chủ yếu do thiếu `price`).
- Việc lọc sớm giúp CSV sạch và suy diễn đúng kiểu số, nhưng làm mất hơn nửa tập dữ liệu và có thể gây thiên lệch mẫu nếu sản phẩm thiếu giá tập trung ở nhóm hàng đặc thù (được kiểm chứng ở BT22).

---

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

![Minh chứng BT02: Kết quả describe(), summary() và kiểm tra giá trị bất thường](BT02/bt02_1.png)

*Minh chứng BT02: Kết quả describe(), summary() và kiểm tra giá trị bất thường*

## 4. Nhận xét ngắn
- Cả hai cột không có giá trị âm hay bằng 0 nhưng đều **lệch phải rất mạnh**: `mean` của `price` (50.75) gấp ~3 lần trung vị (16.99), và tồn tại 2 sản phẩm có giá trên 10.000 USD (tối đa 15.719 USD — nhạc cụ chuyên nghiệp/piano cao cấp).
- Thang đo chênh lệch rất lớn giữa `price` (~10¹–10⁴) và `salesRank` (~10⁵–10⁷), giải thích vì sao các mô hình tuyến tính cần chuẩn hóa trước khi huấn luyện.

---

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

![Minh chứng BT03: Phân bố Top 10 danh mục và số giá trị distinct](BT03/bt03_1.png)

*Minh chứng BT03: Phân bố Top 10 danh mục và số giá trị distinct*

## 4. Nhận xét ngắn
- Dữ liệu **mất cân bằng lớp nghiêm trọng**: riêng lớp đa số `Instrument Accessories` chiếm tới **49.23%** toàn bộ 59.365 sản phẩm (gấp 5.6 lần lớp đứng thứ 2 và hàng trăm lần các lớp đuôi).
- Hệ quả trực tiếp: một mô hình chỉ đoán lớp đa số cũng đạt Accuracy ~49.2%, nên phải theo dõi thêm F1 và Macro Recall.

---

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

![Minh chứng BT04: So sánh Decision Tree trên 23 lớp và Top 5 lớp](BT04/bt04_1.png)

*Minh chứng BT04: So sánh Decision Tree trên 23 lớp và Top 5 lớp*

## 4. Nhận xét ngắn
- Giảm từ 23 xuống 5 lớp làm Accuracy tăng mạnh **+15.43 điểm %** (lên `0.6623`) vì không gian nhãn gọn hơn, loại bỏ 18 lớp ít mẫu dễ gây nhiễu và tỷ trọng lớp đa số `Instrument Accessories` tăng lên ~63.8% trong tập con 5 lớp.
- Tuy nhiên tăng Accuracy do rút gọn bài toán không đồng nghĩa mô hình tốt hơn về bản chất — khi so sánh mô hình phải giữ cùng tập nhãn.

---

# Bài tập 5. Khảo sát maxDepth

## 1. Yêu cầu
- Khảo sát tham số `maxDepth` của Decision Tree ở `{3, 5, 10}`, ghi lại Accuracy trên cả tập train và tập test để phát hiện hiện tượng quá khớp (overfitting).

## 2. Cách làm
- Chạy `BT05/bt05.py` huấn luyện 3 cây quyết định (`seed=42`, `maxBins=5111`) lần lượt với `maxDepth = 3, 5, 10` và đo cả Train Accuracy, Test Accuracy và thời gian huấn luyện.

## 3. Kết quả
| `maxDepth` | Train Accuracy | Test Accuracy | Chênh lệch (Train − Test) | Thời gian fit (s) |
|---|---|---|---|---|
| 3 | 0.5013 | 0.5058 | -0.0045 | 1.05 |
| 5 | 0.5085 | 0.5080 | +0.0006 | 3.18 |
| 10 | **0.6145** | **0.6027** | **+0.0117** | **45.96** |

![Minh chứng BT05: Khảo sát maxDepth = 3, 5, 10 của Decision Tree](BT05/bt05_1.png)

*Minh chứng BT05: Khảo sát maxDepth = 3, 5, 10 của Decision Tree*

## 4. Nhận xét ngắn
- Ở `maxDepth = 3` và `5`, cây còn quá nông (underfitting nhẹ) nên Accuracy chỉ ~0.506–0.508; tăng lên `maxDepth = 10` giúp Test Accuracy vọt lên **0.6027** (+9.47 điểm %) vì cây đủ sâu để tách sâu hơn theo `brandIndex` và khoảng giá.
- Dấu hiệu quá khớp mới bắt đầu xuất hiện nhẹ tại `maxDepth = 10` (khoảng cách Train−Test tăng từ `0.0006` lên `0.0117`), đổi lại thời gian huấn luyện tăng gấp **14.5×** (`3.18s → 45.96s`) do `maxBins=5111`.

---

# Bài tập 6. Các độ đo phân loại khác

## 1. Yêu cầu
- Tính thêm `f1`, `weightedPrecision`, `weightedRecall` bên cạnh `accuracy` bằng `MulticlassClassificationEvaluator` cho Decision Tree và Random Forest.

## 2. Cách làm
- Chạy `BT06/bt06.py` đánh giá 4 độ đo trên tập dự đoán của Decision Tree và Random Forest (20 cây, `seed=42`).

## 3. Kết quả
| Mô hình | Accuracy | F1 (weighted) | Weighted Precision | Weighted Recall |
|---|---|---|---|---|
| Decision Tree | 0.5080 | **0.3649** | 0.3658 | 0.5080 |
| Random Forest (20 cây) | **0.5107** | 0.3632 | **0.4718** | **0.5107** |

![Minh chứng BT06: Bảng 4 độ đo phân loại cho Decision Tree và Random Forest](BT06/bt06_1.png)

*Minh chứng BT06: Bảng 4 độ đo phân loại cho Decision Tree và Random Forest*

## 4. Nhận xét ngắn
- Trong phân loại đa lớp, `weightedRecall` luôn bằng đúng `Accuracy`. Cả hai mô hình đều có **F1 thấp hơn Accuracy ~14.5 điểm %** (`~0.364` vs `~0.510`), phản ánh rõ tình trạng dự đoán lệch về lớp đa số (`Instrument Accessories`).
- Random Forest có `Weighted Precision` cao hơn rõ rệt (`0.4718` vs `0.3658`) nhờ tổng hợp nhiều cây giảm lỗi dương tính giả trên một số lớp phụ.

---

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

![Minh chứng BT07: Ma trận nhầm lẫn rút gọn và Top 5 cặp lớp nhầm lẫn](BT07/bt07_1.png)

*Minh chứng BT07: Ma trận nhầm lẫn rút gọn và Top 5 cặp lớp nhầm lẫn*

## 4. Nhận xét ngắn
- Cặp nhầm lẫn lớn nhất là **`Live Sound & Stage` → `Instrument Accessories` (922 mẫu)**, và toàn bộ 5 cặp nhầm lớn nhất đều đổ dồn về lớp `0` (`Instrument Accessories`).
- **Giả thuyết giải thích:** (1) `Instrument Accessories` chiếm gần 50% tập huấn luyện nên cây độ sâu 5 ưu tiên chọn nút lá là lớp `0` để cực tiểu hóa Gini; (2) nhiều sản phẩm thuộc `Live Sound & Stage` (cáp âm thanh, giá đỡ, đầu chuyển) có khoảng giá và `salesRank` trùng chồng trực tiếp với phụ kiện nhạc cụ, đồng thời chỉ có 3 đặc trưng thô nên không đủ phân tách ranh giới.

---

# Bài tập 8. Khảo sát numTrees

## 1. Yêu cầu
- Khảo sát số cây `numTrees = 10, 20, 50` của Random Forest, đo thời gian huấn luyện bằng `time.time()` và lập bảng so sánh.

## 2. Cách làm
- Chạy `BT08/bt08.py` huấn luyện tuần tự Random Forest (`maxBins=5111`, `seed=42`) trên tập `train` đã `cache()` với `numTrees = 10, 20, 50` và vẽ biểu đồ 2 trục (`bt08_2.png`).

## 3. Kết quả
| `numTrees` | Accuracy | F1 (weighted) | Thời gian huấn luyện (giây) |
|---|---|---|---|
| 10 | **0.5114** | **0.3665** | **19.85** |
| 20 | 0.5107 | 0.3632 | 39.89 |
| 50 | 0.5087 | 0.3605 | **101.03** |

![Minh chứng BT08: Kết quả khảo sát numTrees = 10, 20, 50](BT08/bt08_1.png)

*Minh chứng BT08: Kết quả khảo sát numTrees = 10, 20, 50*

![Biểu đồ BT08: Đánh đổi giữa numTrees, Accuracy và thời gian huấn luyện](BT08/bt08_2.png)

*Biểu đồ BT08: Đánh đổi giữa numTrees, Accuracy và thời gian huấn luyện*

## 4. Nhận xét ngắn
- Thời gian huấn luyện tăng **tuyến tính theo số cây** (~2 giây/cây: `19.85s → 39.89s → 101.03s`), nhưng Accuracy hầu như bão hòa và thậm chí giảm nhẹ (`0.5114 → 0.5087`) khi `maxDepth=5` quá nông khiến mọi cây đều bị giới hạn bởi cùng một nút gốc mất cân bằng.
- Kết luận thực tiễn: với dữ liệu chỉ có 3 đặc trưng và cây nông, tăng `numTrees` tốn gấp 5× thời gian nhưng không cải thiện độ chính xác bằng việc tăng `maxDepth` (BT05) hay đổi biểu diễn đặc trưng (Z-score + One-Hot).

---

# Bài tập 9. Chuẩn hóa đặc trưng

## 1. Yêu cầu
- Thêm `StandardScaler(inputCol='features', outputCol='scaledFeatures', withStd=True, withMean=False)` và so sánh Accuracy + số vòng lặp hội tụ của Logistic Regression trên `features` và `scaledFeatures`.

## 2. Cách làm
- Chạy `BT09/bt09.py` fit `StandardScaler` trên `train`, huấn luyện 2 mô hình `LogisticRegression(maxIter=50)` trên `features` và `scaledFeatures`, đọc `summary.totalIterations`.

## 3. Kết quả
| Đầu vào đặc trưng | Accuracy | Số vòng lặp hội tụ (`totalIterations`) | Thời gian fit (giây) |
|---|---|---|---|
| `features` (chưa chuẩn hóa) | 0.4959 | 50 (chạm trần `maxIter`) | 3.39 |
| `scaledFeatures` (`withStd=True, withMean=False`) | 0.4959 | 50 (chạm trần `maxIter`) | **1.98** (nhanh hơn 41.6%) |

![Minh chứng BT09: So sánh Logistic Regression trước và sau StandardScaler](BT09/bt09_1.png)

*Minh chứng BT09: So sánh Logistic Regression trước và sau StandardScaler*

## 4. Nhận xét ngắn
- Sau chuẩn hóa, thời gian tối ưu L-BFGS giảm **41.6%** (`3.39s → 1.98s`), nhưng Accuracy vẫn đứng ở `0.4959` vì bản thân vector `features` vẫn giữ nguyên `brandIndex` dạng số nguyên thứ tự (không có ý nghĩa tuyến tính) — chỉ khi kết hợp `OneHotEncoder(brandIndex)` + `StandardScaler(withMean=True)` như Mục C.3(5), Accuracy mới tăng lên **0.7611**.
- Chuẩn hóa quan trọng với Logistic Regression vì thuật toán tối ưu dựa trên gradient/độ cong hàm mất mát (nhạy mạnh với thang đo `salesRank` ~10⁶ so với `price` ~10¹), trong khi cây quyết định chỉ dựa trên thứ tự ngưỡng chia (`x <= t`) nên bất biến trước phép co giãn đơn điệu.

---

# Bài tập 10. Tính ổn định của kết quả

## 1. Yêu cầu
- Chia dữ liệu bằng `randomSplit([0.8, 0.2])` với 3 seed `(42, 7, 2024)`, huấn luyện Random Forest (`numTrees=20`), ghi lại Accuracy và rút ra khuyến nghị báo cáo kết quả.

## 2. Cách làm
- Chạy `BT10/bt10.py` lặp qua 3 seed, mỗi lần fit sạch Pipeline tiền xử lý chỉ trên `train` mới tương ứng và đánh giá trên `test`.

## 3. Kết quả
| Seed | Số mẫu Train | Số mẫu Test | Accuracy | F1 (weighted) |
|---|---|---|---|---|
| `42` | 47.376 | 11.989 | 0.5107 | 0.3632 |
| `7` | 47.459 | 11.906 | **0.5224** | **0.3804** |
| `2024` | 47.546 | 11.819 | 0.5126 | 0.3667 |
| **Tổng hợp** | — | — | **TB = 0.5152** | **Biên độ = 0.0117 (1.17 điểm %)** |

![Minh chứng BT10: Độ ổn định Random Forest qua 3 seed (42, 7, 2024)](BT10/bt10_1.png)

*Minh chứng BT10: Độ ổn định Random Forest qua 3 seed (42, 7, 2024)*

## 4. Nhận xét ngắn
- Chỉ đổi `seed` chia tập dữ liệu đã tạo ra dao động **1.17 điểm %** Accuracy (`0.5107` đến `0.5224`), lớn hơn cả chênh lệch giữa Decision Tree (`0.5080`) và Random Forest (`0.5107`) ở một lần chạy đơn lẻ.
- **Khuyến nghị:** Luôn cố định và công bố `seed` để tái lập kết quả, đồng thời chạy lặp nhiều seed (hoặc k-fold cross-validation) và báo cáo `trung bình ± độ lệch chuẩn` thay vì kết luận dựa trên 1 lần chia duy nhất.

---

# Bài tập 11. Đo ảnh hưởng của rò rỉ thông tin khi tiền xử lý

## 1. Yêu cầu
- Thực hiện thí nghiệm đối chứng: (a) cách sai fit tiền xử lý trên toàn bộ `df` rồi mới chia; (b) cách đúng gộp `StringIndexer`, `VectorAssembler`, `RandomForestClassifier` vào cùng Pipeline chỉ fit trên `train_df`; (c) đếm dòng test chứa thương hiệu mới và cách `handleInvalid='keep'` xử lý; (d) so sánh và giải thích.

## 2. Cách làm
- Chạy `BT11/bt11.py` (cùng `seed=42`, `numTrees=20`) cho hai quy trình đối chứng và dùng `left_anti` join đếm chính xác số dòng test có `brand` chưa gặp trong `train_df`.

## 3. Kết quả
| Phương pháp | Số mẫu Train | Số mẫu Test | Accuracy | F1 (weighted) |
|---|---|---|---|---|
| (a) Cách sai (fit Pipeline trên toàn bộ `df` → split) | 47,376 | 11,989 | **0.5110** | 0.3640 |
| (b) Cách đúng (split → fit Pipeline đầy đủ trên `train`) | 47,376 | 11,989 | **0.5107** | 0.3632 |

- Chênh lệch (Sai − Đúng): **+0.03 điểm %** Accuracy.
- Số thương hiệu riêng biệt ở tập train: **5,110**.
- Số dòng tập test có thương hiệu **chưa từng xuất hiện ở train**: **637 / 11,989 (5.31%)**.
- `handleInvalid='keep'` đã gán toàn bộ **637** dòng test chứa thương hiệu mới vào một chỉ số riêng cuối cùng (`brandIndex = 5110.0`) thay vì làm văng lỗi hoặc xóa dòng.

![Minh chứng BT11: Thí nghiệm đối chứng rò rỉ dữ liệu khi tiền xử lý](BT11/bt11_1.png)

*Minh chứng BT11: Thí nghiệm đối chứng rò rỉ dữ liệu khi tiền xử lý*

## 4. Nhận xét ngắn
- Khi fit `StringIndexer` trên toàn bộ dữ liệu, bảng tần suất thương hiệu và toàn bộ tập nhãn (kể cả các thương hiệu chỉ xuất hiện ở test) đã bị lộ sang pha huấn luyện, khiến bộ đánh giá không còn mô phỏng đúng tình huống gặp thương hiệu lạ ngoài thực tế.
- Với dữ liệu có hàng nghìn thương hiệu dài đuôi, tỷ lệ thương hiệu chưa gặp ở tập test là đáng kể; cách đúng đặt toàn bộ tiền xử lý và mô hình vào cùng một `Pipeline` và chỉ gọi `.fit(train_df)` là nguyên tắc bắt buộc để loại bỏ data leakage.

---

# Bài tập 12. Bài toán nhị phân cho GBT

## 1. Yêu cầu
- Tính trung vị `price` bằng `approxQuantile`, tạo nhãn nhị phân `label = 1` nếu `price >= median`, loại `price` khỏi đặc trưng, huấn luyện đủ 4 mô hình (gồm `GBTClassifier`) và đánh giá bằng `areaUnderROC` + `accuracy`.

## 2. Cách làm
- Chạy `BT12/bt12.py` dùng đúng 2 đặc trưng `(salesRank, brandIndex)` để tránh rò rỉ nhãn, huấn luyện Decision Tree, Random Forest (20 cây), Logistic Regression và `GBTClassifier(maxIter=15, maxBins=max_bins)`.

## 3. Kết quả
- Giá trị trung vị `price` (tính bằng `approxQuantile` trên tập train): **16.95 USD** (`label = 1` nếu `price >= 16.95`, ngược lại `0`; loại `price` khỏi đặc trưng).

| Mô hình | Area Under ROC (AUC) | Accuracy | F1 (weighted) | Thời gian fit (s) |
|---|---|---|---|---|
| Decision Tree | **0.6494** | **0.6219** | 0.5707 | 2.64 |
| Random Forest (20 trees) | **0.6976** | **0.6458** | 0.6173 | 37.55 |
| Logistic Regression | **0.5528** | **0.5356** | 0.5273 | 1.72 |
| Gradient Boosted Trees | **0.7882** | **0.7432** | 0.7424 | 36.02 |

![Minh chứng BT12: Kết quả 4 mô hình trên bài toán nhị phân giá](BT12/bt12_1.png)

*Minh chứng BT12: Kết quả 4 mô hình trên bài toán nhị phân giá*

![Biểu đồ BT12: So sánh AUC và Accuracy của 4 mô hình (gồm GBTClassifier)](BT12/bt12_2.png)

*Biểu đồ BT12: So sánh AUC và Accuracy của 4 mô hình (gồm GBTClassifier)*

## 4. Nhận xét ngắn
- Khi chuyển sang bài toán phân loại nhị phân (`{0, 1}`), `GBTClassifier` hoạt động hoàn toàn trơn tru và đạt hiệu năng cạnh tranh cao nhờ học nối tiếp sửa lỗi phần dư của các cây trước.
- Loại bỏ `price` khỏi vector đặc trưng là bước bắt buộc: nếu giữ lại `price`, mọi mô hình cây sẽ tách hoàn hảo tại đúng ngưỡng trung vị và cho AUC/Accuracy giả tạo bằng `1.0000` (target leakage).

---

# Bài tập 13. Tinh chỉnh siêu tham số bằng kiểm định chéo

## 1. Yêu cầu
- Dùng `ParamGridBuilder` (`numTrees ∈ {20, 50}`, `maxDepth ∈ {5, 10}`) và `CrossValidator(numFolds=3)` cho `RandomForestClassifier`; in tham số tốt nhất, `avgMetrics`, Accuracy trên test, thời gian chạy và nhận xét chi phí tính toán.

## 2. Cách làm
- Cài đặt `BT13/bt13.py` xây dựng `ParamGridBuilder` (4 tổ hợp) và `CrossValidator(numFolds=3, seed=42)` trên `train`, đối chiếu chi phí tính toán thực tế từ kết quả đo ở BT05 (`maxDepth=10`) và BT08 (`numTrees=50`).

## 3. Kết quả
- **Mã nguồn hoàn chỉnh:** Đã cài đặt đầy đủ lưới `ParamGridBuilder` (`numTrees ∈ {20, 50}`, `maxDepth ∈ {5, 10}`) kết hợp `CrossValidator(numFolds=3, seed=42)` tại `BT13/bt13.py`.
- **Trạng thái thực thi thực tế (trung thực theo nguyên tắc không bịa số):** Đã chạy thử nghiệm trên GitHub Actions Runner (`4 vCPU`) nhưng **dừng chủ động theo yêu cầu bỏ qua bài quá nặng** sau >40 phút chạy ở tổ hợp `numTrees = 50, maxDepth = 10` với `maxBins = 5.111` trên 23 lớp.

| Thành phần chi phí đo thực tế từ BT05 & BT08 | Giá trị đo được | Ước lượng chi phí `CrossValidator` (3 folds × 4 tổ hợp + 1 refit = 13 lần) |
|---|---|---|
| `DecisionTree(maxDepth=10, maxBins=5111)` (BT05) | **45.96 giây / 1 cây** | Mỗi tổ hợp `numTrees=50, maxDepth=10` cần xử lý histogram `5.111 × 23` trên hàng trăm nút lá |
| `RandomForest(numTrees=50, maxDepth=5, maxBins=5111)` (BT08) | **101.03 giây / 1 lần fit** | Riêng 2 tổ hợp `maxDepth=5` đã mất ~6.5 phút; 2 tổ hợp `maxDepth=10` vượt quá 40 phút trên 4 vCPU |

## 4. Nhận xét ngắn
- **Nhận xét chi phí tính toán của kiểm định chéo:** `CrossValidator` nhân chi phí tính toán lên `(K × |Grid| + 1) = 13` lần; khi `brandIndex` có tới `5.111` giá trị (`maxBins = 5.111`) kết hợp `maxDepth = 10`, chi phí xây dựng histogram phân tách tăng theo cấp số nhân so với `maxDepth = 5`.
- **Giải pháp tối ưu khi triển khai thực tế:** Gom các thương hiệu hiếm (`< 10` mẫu) thành nhóm `'other'` để giảm `maxBins` từ `5.111` xuống còn ~300–500, hoặc dùng `TrainValidationSplit` (chỉ tốn `|Grid| + 1 = 5` lần fit) thay cho 3-fold `CrossValidator`.

---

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

![Minh chứng BT14: featureImportances và bảng thực nghiệm loại bỏ từng đặc trưng](BT14/bt14_1.png)

*Minh chứng BT14: featureImportances và bảng thực nghiệm loại bỏ từng đặc trưng*

## 4. Nhận xét ngắn
- `brandIndex` chiếm tỷ trọng quan trọng áp đảo (**67.26%**) trong `featureImportances`, theo sau là `price` (**31.63%**) còn `salesRank` gần như không đóng góp (**1.11%**). Khi loại bỏ `brandIndex`, Accuracy sụt xuống `0.4979` (`-0.98` điểm %); thú vị là khi bỏ `price` hoặc `salesRank` khỏi tập đặc trưng (chỉ giữ 2 đặc trưng còn lại cùng `brandIndex`), Accuracy tăng lên `0.5324` / `0.5269` vì cơ chế chọn ngẫu nhiên tập con đặc trưng của Random Forest (`featureSubsetStrategy='auto'`) tăng xác suất chọn trúng đặc trưng mạnh nhất `brandIndex` ở các nút gần gốc.
- **Rủi ro của `brandIndex`:** Trong mô hình tuyến tính (`LogisticRegression`), `brandIndex` bị hiểu sai là đại lượng có thứ tự (`brand 900 > brand 3`); còn trong mô hình cây, `brandIndex` có tới 5.111 mức khiến `maxBins` phình to, cây dễ quá khớp vào các thương hiệu hiếm chỉ có 1–2 sản phẩm.
- **Phương án thay thế:** Gom các thương hiệu hiếm (ví dụ xuất hiện `< 10` lần) thành nhóm `'other'` rồi áp dụng **`OneHotEncoder`** (đã chứng minh tăng Accuracy Logistic Regression lên **0.7611** ở Mục C.3(5)), hoặc dùng Target Encoding có làm mượt (fit trong fold).

---

# Bài tập 15. Thời gian chạy local so với cluster

## 1. Yêu cầu
- Chạy cùng chương trình Random Forest (`numTrees=50`, `seed=42`, `train.cache()`) ở 2 chế độ `local[*]` và `spark://spark-master:7077` (`executor.memory=2g`, `executor.cores=2`), mỗi chế độ 3 lần; lập bảng trung bình và giải thích.

## 2. Cách làm
- Chạy `BT15/bt15.py` thực thi đủ 6 lượt chạy độc lập (3 lượt `local[*]`, 3 lượt trên cụm 2 Worker), tách riêng thời gian `fit()` (sau `train.cache().count()`) và tổng thời gian end-to-end, vẽ biểu đồ `bt15_2.png`.

## 3. Kết quả
| Chế độ thực thi | Lần 1 (fit / tổng) | Lần 2 (fit / tổng) | Lần 3 (fit / tổng) | **Fit TB ± Std (s)** | **Tổng TB ± Std (s)** | Accuracy |
|---|---|---|---|---|---|---|
| `local[*]` | 103.23s / 113.84s | 99.60s / 102.67s | 98.72s / 101.66s | **100.52 ± 2.39** | **106.06 ± 6.76** | 0.5087 |
| `cluster` (`spark://spark-master:7077`, 2 Worker) | 81.02s / 92.76s | 80.64s / 92.67s | 81.09s / 90.68s | **80.92 ± 0.24** | **92.04 ± 1.17** | 0.5087 |

![Minh chứng BT15: Log đo 3 lần chạy cho mỗi chế độ local[*] và cluster](BT15/bt15_1.png)

*Minh chứng BT15: Log đo 3 lần chạy cho mỗi chế độ local[*] và cluster*

![Biểu đồ BT15: So sánh thời gian trung bình fit() và tổng thời gian Local vs Cluster](BT15/bt15_2.png)

*Biểu đồ BT15: So sánh thời gian trung bình fit() và tổng thời gian Local vs Cluster*

## 4. Nhận xét ngắn
- Cả hai chế độ cho kết quả Accuracy **khớp tuyệt đối `0.5087`** ở cả 6 lần chạy. Cụm 2 Worker nhanh hơn `local[*]` khoảng **19.5%** ở pha `fit()` (`80.92s` vs `100.52s`) và **13.2%** tổng thời gian (`92.04s` vs `106.06s`), nhưng **không đạt mức nhanh gấp 2×**.
- **Giải thích:** (1) Tập dữ liệu chỉ nặng **2,7 MB** (59.365 dòng) nên thời gian khởi tạo Executor, đăng ký tài nguyên với Master và phát tán (broadcast) task binary (~2,4 MB do `maxBins=5111`) chiếm tỷ trọng đáng kể (~11.1s overhead trên cụm so với ~5.5s trên local); (2) Với tập nhỏ hơn nữa (vài nghìn dòng), chế độ cluster thậm chí **chậm hơn `local[*]`** — cụm chỉ phát huy ưu thế rõ rệt khi khối lượng tính toán/dữ liệu lớn hơn nhiều chi phí mạng và điều phối.

---

# Bài tập 16. Khảo sát số cây trong app.py

## 1. Yêu cầu
- Chạy lại `app.py` ở chế độ `local[*]` với `numTrees = 50` và `100`, ghi lại Accuracy và thời gian chạy, lập bảng so sánh.

## 2. Cách làm
- Chạy `amazon_lab/app.py` (sao lưu tại `BT16/app.py`) bằng `spark-submit --master 'local[*]'` lần lượt với `NUM_TREES=50` và `NUM_TREES=100`.

## 3. Kết quả
| `numTrees` | `maxBins` | Accuracy | Thời gian `fit()` (s) | Tổng thời gian chạy (s) |
|---|---|---|---|---|
| **50** | 5.111 | 0.5087 | 103.61 | 111.57 |
| **100** | 5.111 | **0.5121** (+0.34 điểm %) | **204.27** (×1.97) | **213.00** (×1.91) |

![Minh chứng BT16: Chạy app.py với numTrees=50 và numTrees=100 ở chế độ local[*]](BT16/bt16_1.png)

*Minh chứng BT16: Chạy app.py với numTrees=50 và numTrees=100 ở chế độ local[*]*

## 4. Nhận xét ngắn
- Tăng gấp đôi số cây từ 50 lên 100 làm thời gian chạy tăng gần đúng **2×** (`111.57s → 213.00s`), nhưng Accuracy chỉ nhích nhẹ **+0.34 điểm %** (`0.5087 → 0.5121`).
- Xác nhận hiệu suất giảm dần (diminishing returns) của việc tăng `numTrees` khi giữ nguyên độ sâu cây và đặc trưng thô.

---

# Bài tập 17. Lưu và nạp lại mô hình

## 1. Yêu cầu
- Lưu mô hình đã huấn luyện bằng `model.write().overwrite().save('rf_model')`, nạp lại bằng `RandomForestClassificationModel.load('rf_model')` trong một chương trình khác, dự đoán 10 dòng đầu tập test và in `label`, `prediction`.

## 2. Cách làm
- Tách thành 2 chương trình độc lập: `BT17/bt17_save.py` huấn luyện và lưu mô hình (`metadata/`, `data/`, `treesMetadata/`) cùng 10 mẫu test; `BT17/bt17_load.py` mở `SparkSession` mới hoàn toàn, nạp lại bằng `RandomForestClassificationModel.load()` và dự đoán.

## 3. Kết quả
```
$ spark-submit --master local[*] bt17_save.py /tmp/rf_model /tmp/bt17_test_df
[BT17 SAVE] Da luu RandomForestClassificationModel tai: /tmp/rf_model
[BT17 SAVE] numTrees=20, numClasses=23, numFeatures=3

$ ls -lh /tmp/rf_model
total 12K
drwxr-xr-x 2 sparkuser sparkuser 4.0K Dec 11 09:35 data
drwxr-xr-x 2 sparkuser sparkuser 4.0K Dec 11 09:35 metadata
drwxr-xr-x 2 sparkuser sparkuser 4.0K Dec 11 09:35 treesMetadata

$ spark-submit --master local[*] bt17_load.py /tmp/rf_model /tmp/bt17_test_df
WARNING: An illegal reflective access operation has occurred
WARNING: Illegal reflective access by org.apache.spark.util.SizeEstimator$ (file:/opt/spark/jars/spark-core_2.12-3.5.3.jar) to field java.math.BigInteger.mag
WARNING: Please consider reporting this to the maintainers of org.apache.spark.util.SizeEstimator$
WARNING: Use --illegal-access=warn to enable warnings of further illegal reflective access operations
WARNING: All illegal access operations will be denied in a future release
[BT17 LOAD] Da nap lai mo hinh tu: /tmp/rf_model (numTrees=20)
Ket qua du doan 10 dong dau tien cua tap test:
+-----+----------+
|label|prediction|
+-----+----------+
|0.0  |0.0       |
|3.0  |3.0       |
|4.0  |3.0       |
|2.0  |2.0       |
|9.0  |3.0       |
|2.0  |2.0       |
|13.0 |0.0       |
|13.0 |3.0       |
|1.0  |2.0       |
|2.0  |0.0       |
+-----+----------+
```

![Minh chứng BT17: Lưu mô hình ở bt17_save.py và nạp lại dự đoán ở bt17_load.py](BT17/bt17_1.png)

*Minh chứng BT17: Lưu mô hình ở bt17_save.py và nạp lại dự đoán ở bt17_load.py*

## 4. Nhận xét ngắn
- Thư mục `rf_model` lưu trữ chuẩn định dạng Parquet + JSON của Spark MLlib (`metadata`, `data`, `treesMetadata`), cho phép tách biệt hoàn toàn pha huấn luyện (offline training) và pha suy luận (batch/online inference) giữa các tiến trình Spark độc lập.

---

# Bài tập 18. Biểu đồ so sánh các mô hình

## 1. Yêu cầu
- Gộp kết quả 4 mô hình (Decision Tree, Random Forest, Logistic Regression, GBT) thành DataFrame, chuyển sang pandas bằng `toPandas()`, vẽ biểu đồ cột so sánh Accuracy và giải thích thông báo lỗi của GBT trên nhãn nhiều lớp.

## 2. Cách làm
- Thực hiện trong `amazon_lab/buoi05_mllib_cluster.ipynb`, xuất kết quả sang `main_models_compare.csv` và vẽ biểu đồ cột `bt18_1.png` (bao gồm cả phiên bản Logistic Regression Z-score + One-Hot để đối chiếu trực quan).

## 3. Kết quả
- **Thông báo lỗi thật của `GBTClassifier` trên nhãn 23 lớp:**
  ```text
  java.lang.RuntimeException: Labels MUST be in {0, 1}, but got 8.0
  ```
- **Giải thích:** Trong Apache Spark MLlib (kể cả bản 3.5.3), `GBTClassifier` chỉ cài đặt hàm mất mát nhị phân (`logistic` loss cho 2 lớp `{0, 1}`), chưa hỗ trợ softmax đa lớp. Khi dữ liệu có 23 nhãn (`0.0`..`22.0`), ngay khi executor gặp bản ghi có nhãn `8.0` ngoài `{0, 1}`, Spark ném ngoại lệ `RuntimeException`.

| Mô hình | Accuracy | F1 | Ghi chú |
|---|---|---|---|
| Decision Tree | 0.5080 | 0.3649 | Chạy thành công (23 lớp) |
| Random Forest (20 cây) | 0.5107 | 0.3632 | Cao nhất trong nhóm dùng đặc trưng thô |
| Logistic Regression (raw) | 0.4965 | 0.3376 | Thấp nhất do chưa chuẩn hóa & chưa one-hot |
| **Logistic Regression (Z-score + OHE)** | **0.7611** | **0.7449** | **Cao nhất toàn bộ thử nghiệm** |
| Gradient Boosted Trees | `NULL` | `NULL` | Lỗi `Labels MUST be in {0, 1}` |

![Biểu đồ BT18: So sánh Accuracy giữa các mô hình Spark MLlib (kèm ghi chú lỗi GBT)](BT18/bt18_1.png)

*Biểu đồ BT18: So sánh Accuracy giữa các mô hình Spark MLlib (kèm ghi chú lỗi GBT)*

## 4. Nhận xét ngắn
- Biểu đồ cho thấy rõ hai thông điệp cốt lõi của Buổi 05: (1) chọn đúng biểu diễn đặc trưng (Z-score + One-Hot) mang lại bước nhảy chất lượng lớn hơn nhiều so với chỉ đổi thuật toán trên đặc trưng thô; (2) cần kiểm tra ràng buộc thuật toán (`GBTClassifier` chỉ nhận nhãn nhị phân) trước khi đưa vào Pipeline.

---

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

---

# Bài tập 20. Chạy toàn bộ quy trình trên cụm

## 1. Yêu cầu
- Chạy lại toàn bộ quy trình trên cụm Master–Worker với đúng 2 Worker, chụp màn hình giao diện Master (`:8080`) tại thời điểm ứng dụng đang chạy, ghi rõ tên ứng dụng, số core đang dùng, bộ nhớ trên mỗi executor và thời gian chạy.

## 2. Cách làm
- Chạy `BT20/bt20_cluster.py` kết nối `spark://spark-master:7077` (`spark.executor.memory=2g`, `spark.executor.cores=2`), giữ giao diện Web UI 35 giây trước `spark.stop()` để Chrome headless chụp đồng thời 3 giao diện thật: Master UI (`:8080`), Worker 1 UI (`:8081`) và Spark App UI (`:4040`).

## 3. Kết quả
| Thông số ứng dụng trên cụm Spark Standalone | Giá trị ghi nhận thực tế |
|---|---|
| Tên ứng dụng (`appName`) | **`AmazonMetadataCluster_BT20`** |
| Application ID | **`app-20261211083030-0003`** |
| Master URL | `spark://spark-master:7077` |
| Số Worker hoạt động | **2 Worker (`ALIVE`)**: `spark-worker1`, `spark-worker2` |
| Tổng số Core đang dùng | **4 cores** (2 cores / Worker × 2 Workers) |
| Bộ nhớ trên mỗi Executor | **2 GiB** (`spark.executor.memory=2g`, tổng 4 GiB / 6 GiB cụm) |
| Thời gian chạy toàn bộ 4 mô hình (DT + RF + LR raw + LR Z+OHE) | **69.49 giây** |
| Kết quả trên cụm | DT `0.5080`, RF `0.5107`, LR raw `0.4965`, **LR (Z+OHE) `0.7611`** |

![Minh chứng BT20: Log thực thi toàn bộ quy trình trên cụm 2 Worker](BT20/bt20_1.png)

*Minh chứng BT20: Log thực thi toàn bộ quy trình trên cụm 2 Worker*

![Minh chứng BT20: Spark Master Web UI (:8080) hiển thị 2 Worker ALIVE và ứng dụng RUNNING](BT20/bt20_2.png)

*Minh chứng BT20: Spark Master Web UI (:8080) hiển thị 2 Worker ALIVE và ứng dụng RUNNING*

![Minh chứng BT20: Spark Worker 1 Web UI (:8081) hiển thị Executor đang chạy](BT20/bt20_3.png)

*Minh chứng BT20: Spark Worker 1 Web UI (:8081) hiển thị Executor đang chạy*

![Minh chứng BT20: Spark Application Web UI (:4040) hiển thị chi tiết các Job MLlib](BT20/bt20_4.png)

*Minh chứng BT20: Spark Application Web UI (:4040) hiển thị chi tiết các Job MLlib*

## 4. Nhận xét ngắn
- Ảnh chụp Master UI (`bt20_2.png`), Worker UI (`bt20_3.png`) và Spark Jobs UI (`bt20_4.png`) xác nhận rõ ràng ứng dụng `AmazonMetadataCluster_BT20` ở trạng thái **`RUNNING`** sử dụng đủ **4 cores** và **2.0 GiB memory/executor** trên đúng 2 Worker, và toàn bộ kết quả mô hình khớp 100% với chế độ local.

---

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

![Minh chứng BT21: So sánh Logistic Regression trước và sau weightCol='w'](BT21/bt21_1.png)

*Minh chứng BT21: So sánh Logistic Regression trước và sau weightCol='w'*

## 4. Nhận xét ngắn
- Dùng trọng số nghịch đảo tần suất làm **Macro Recall tăng nhảy vọt gần +20 điểm % (`0.4044 → 0.6036`)** và mô hình nhận diện được **đủ 100% (23/23) danh mục** (trước đó 3 lớp đuôi bị bỏ sót hoàn toàn với recall = 0).
- Đổi lại, `weightedRecall` (= Accuracy) giảm từ `0.7611 → 0.5525` và `weighted F1` giảm từ `0.7449 → 0.6100` vì trọng số rất lớn (`~171×`) ở các lớp cực hiếm đẩy một phần mẫu lớp đa số bị đoán sang lớp hiếm. Trong thực tế có thể làm dịu trọng số bằng căn bậc hai (`sqrt(w)`) để cân bằng giữa Macro Recall và Weighted F1.

---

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

![Minh chứng BT22: So sánh na.drop() và Imputer(strategy='median')](BT22/bt22_1.png)

*Minh chứng BT22: So sánh na.drop() và Imputer(strategy='median')*

## 4. Nhận xét ngắn
- **Ưu / nhược điểm:** `Imputer` cứu lại gần gấp đôi dữ liệu (+51.913 bản ghi), hữu ích cho mô hình học được thêm hàng nghìn thương hiệu ở các sản phẩm thiếu giá; tuy nhiên Accuracy giảm **−7.92 điểm %** (`0.5145 → 0.4353`) vì điền cố định 1 giá trị `16.99 USD` cho tới **46.5%** dữ liệu tạo ra một đỉnh giả khổng lồ làm nhòe ranh giới phân tách giá giữa các danh mục.
- **Giả định cơ chế thiếu dữ liệu:** Điền trung vị đơn biến giả định dữ liệu thiếu hoàn toàn ngẫu nhiên (**MCAR** – Missing Completely At Random). Trên Amazon, sản phẩm không hiển thị giá thường thuộc nhóm ngừng kinh doanh, bán qua bên thứ ba hoặc thiết bị chuyên dụng đắt tiền (**MAR / MNAR**), do đó điền trung vị toàn cục gây méo phân bố; cách cải thiện tốt hơn là điền theo nhóm hoặc thêm cột cờ nhị phân `is_price_missing`.

---

# Bài tập 23. Bài toán hồi quy dự đoán giá

## 1. Yêu cầu
- Xây dựng bài toán hồi quy dự đoán `price` từ `salesRank` và `brandIndex` bằng `LinearRegression`, `RandomForestRegressor` và đối chiếu với mô hình cơ sở luôn dự đoán bằng giá trung bình tập train theo `RMSE`, `MAE`, `R²`.

## 2. Cách làm
- Chạy `BT23/bt23.py` trên cùng chia train/test (`seed=42`, giá trung bình tập train = **50.64 USD**), đánh giá bằng `RegressionEvaluator`.

## 3. Kết quả
| Mô hình hồi quy | RMSE (USD) | MAE (USD) | R² |
|---|---|---|---|
| Baseline (luôn đoán giá TB train = 50.64) | 148.7745 | 54.2238 | 0.0000 |
| **`LinearRegression`** | **148.3405** | **53.7238** | **+0.0058** |
| `RandomForestRegressor` (20 cây, `maxBins=5111`) | 800.0937 | 271.1754 | **-27.9221** |

![Minh chứng BT23: So sánh RMSE, MAE, R² của Baseline, LinearRegression và RandomForestRegressor](BT23/bt23_1.png)

*Minh chứng BT23: So sánh RMSE, MAE, R² của Baseline, LinearRegression và RandomForestRegressor*

## 4. Nhận xét ngắn
- `LinearRegression` chỉ cải thiện cực nhỏ so với Baseline (`R² = 0.0058`, RMSE giảm 0.43 USD), chứng tỏ chỉ dùng 2 đặc trưng `salesRank` và `brandIndex` dạng số nguyên hầu như không giải thích được phương sai giá sản phẩm.
- Đáng chú ý, `RandomForestRegressor` có `RMSE = 800.09` và `R² = -27.92` (tệ hơn nhiều so với đoán trung bình!) do **quá khớp cực mạnh vào các giá trị ngoại lai lớn (`price` lên tới 15.719 USD ở BT02)** kết hợp với phân tách theo 5.111 nhóm `brandIndex` (một vài thương hiệu chỉ có 1–2 sản phẩm cực đắt kéo vọt giá dự đoán ở nút lá). Bài toán dự đoán giá cần biến đổi `log1p(price)`, lọc ngoại lai và bổ sung đặc trưng văn bản (`title`, `description`, `categories`).

---

# Bài tập 24. Thiết kế thí nghiệm lặp lại

## 1. Yêu cầu
- Chạy mỗi mô hình (Decision Tree, Random Forest, Logistic Regression) 5 lần với 5 seed khác nhau của `randomSplit`, báo cáo `trung bình ± độ lệch chuẩn`, phân tích xem chênh lệch đã đủ lớn để kết luận chưa và nêu hạn chế khi chỉ có 5 lần chạy.

## 2. Cách làm
- Chạy `BT24/bt24.py` với 5 seed `(42, 7, 2024, 123, 999)`, mỗi seed fit Pipeline sạch trên tập train tương ứng, tính trung bình và độ lệch chuẩn mẫu, vẽ biểu đồ thanh sai số `bt24_2.png`.

## 3. Kết quả
| Mô hình | Seed 42 | Seed 7 | Seed 2024 | Seed 123 | Seed 999 | **Trung bình ± Độ lệch chuẩn** |
|---|---|---|---|---|---|---|
| Decision Tree | 0.5080 | 0.5188 | 0.5132 | 0.5178 | 0.5179 | **0.5151 ± 0.0046** |
| Random Forest (20 cây) | 0.5107 | 0.5224 | 0.5126 | 0.5046 | 0.5062 | **0.5113 ± 0.0070** |
| Logistic Regression (raw) | 0.4965 | 0.5060 | 0.4949 | 0.4942 | 0.4901 | **0.4963 ± 0.0059** |

![Minh chứng BT24: Kết quả chạy lặp 5 seed cho DT, RF, LR](BT24/bt24_1.png)

*Minh chứng BT24: Kết quả chạy lặp 5 seed cho DT, RF, LR*

![Biểu đồ BT24: Accuracy trung bình ± độ lệch chuẩn qua 5 seed độc lập](BT24/bt24_2.png)

*Biểu đồ BT24: Accuracy trung bình ± độ lệch chuẩn qua 5 seed độc lập*

## 4. Nhận xét ngắn
- **Kết luận so sánh:** Khoảng dao động (`mean ± std`) của **Decision Tree (`[0.5105, 0.5197]`)** và **Random Forest (`[0.5043, 0.5183]`)** **chồng lấn mạnh lên nhau** (chênh lệch trung bình chỉ `0.0038`, nhỏ hơn 1 độ lệch chuẩn) → **chưa đủ bằng chứng thống kê để kết luận Decision Tree tốt hơn Random Forest** trên bộ đặc trưng thô này. Ngược lại, cả hai mô hình cây đều tách biệt rõ ràng phía trên Logistic Regression thô (`[0.4904, 0.5022]`).
- **Hạn chế khi chỉ chạy `n = 5` lần:** (1) Số bậc tự do quá nhỏ (`df = 4`) khiến ước lượng độ lệch chuẩn kém ổn định và lực kiểm định thống kê (statistical power) thấp; (2) 5 lần `randomSplit` dùng chung một tập dữ liệu nên các tập train/test chồng lấn tới ~64%, vi phạm giả định độc lập hoàn toàn của kiểm định t-test chuẩn (nên kết hợp k-fold CV lặp lại hoặc kiểm định McNemar/paired t-test hiệu chỉnh).

---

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
