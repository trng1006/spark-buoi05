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

![Minh chứng BT20: Log thực thi toàn bộ quy trình trên cụm 2 Worker](bt20_1.png)

*Minh chứng BT20: Log thực thi toàn bộ quy trình trên cụm 2 Worker*

![Minh chứng BT20: Spark Master Web UI (:8080) hiển thị 2 Worker ALIVE và ứng dụng RUNNING](bt20_2.png)

*Minh chứng BT20: Spark Master Web UI (:8080) hiển thị 2 Worker ALIVE và ứng dụng RUNNING*

![Minh chứng BT20: Spark Worker 1 Web UI (:8081) hiển thị Executor đang chạy](bt20_3.png)

*Minh chứng BT20: Spark Worker 1 Web UI (:8081) hiển thị Executor đang chạy*

![Minh chứng BT20: Spark Application Web UI (:4040) hiển thị chi tiết các Job MLlib](bt20_4.png)

*Minh chứng BT20: Spark Application Web UI (:4040) hiển thị chi tiết các Job MLlib*

## 4. Nhận xét ngắn
- Ảnh chụp Master UI (`bt20_2.png`), Worker UI (`bt20_3.png`) và Spark Jobs UI (`bt20_4.png`) xác nhận rõ ràng ứng dụng `AmazonMetadataCluster_BT20` ở trạng thái **`RUNNING`** sử dụng đủ **4 cores** và **2.0 GiB memory/executor** trên đúng 2 Worker, và toàn bộ kết quả mô hình khớp 100% với chế độ local.
