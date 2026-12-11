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

![Minh chứng Cụm Spark 3 node (jps & phân phối amazon_metadata.csv)](thuchanh_cluster_setup.png)

*Minh chứng Cụm Spark 3 node (jps & phân phối amazon_metadata.csv)*

![Minh chứng Thực thi Notebook Mục C.3 trên cụm spark://spark-master:7077](thuchanh_notebook.png)

*Minh chứng Thực thi Notebook Mục C.3 trên cụm spark://spark-master:7077*

## 4. Nhận xét ngắn
- Việc chuẩn hóa Z-score (`withMean=True, withStd=True`) cho 2 biến số kết hợp mã hóa One-Hot cho `brand` đã giúp Logistic Regression nhảy vọt từ **0.4965 → 0.7611** (F1 từ **0.3376 → 0.7449**), vượt xa cả Decision Tree và Random Forest dùng `brandIndex` thô.
- `GBTClassifier` trong Spark MLlib chỉ hỗ trợ phân loại nhị phân (`{0, 1}`), nên ném lỗi đúng như lý thuyết trên bài toán 23 danh mục (được giải quyết bằng bài toán nhị phân ở BT12).
