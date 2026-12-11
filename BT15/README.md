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

![Minh chứng BT15: Log đo 3 lần chạy cho mỗi chế độ local[*] và cluster](bt15_1.png)

*Minh chứng BT15: Log đo 3 lần chạy cho mỗi chế độ local[*] và cluster*

![Biểu đồ BT15: So sánh thời gian trung bình fit() và tổng thời gian Local vs Cluster](bt15_2.png)

*Biểu đồ BT15: So sánh thời gian trung bình fit() và tổng thời gian Local vs Cluster*

## 4. Nhận xét ngắn
- Cả hai chế độ cho kết quả Accuracy **khớp tuyệt đối `0.5087`** ở cả 6 lần chạy. Cụm 2 Worker nhanh hơn `local[*]` khoảng **19.5%** ở pha `fit()` (`80.92s` vs `100.52s`) và **13.2%** tổng thời gian (`92.04s` vs `106.06s`), nhưng **không đạt mức nhanh gấp 2×**.
- **Giải thích:** (1) Tập dữ liệu chỉ nặng **2,7 MB** (59.365 dòng) nên thời gian khởi tạo Executor, đăng ký tài nguyên với Master và phát tán (broadcast) task binary (~2,4 MB do `maxBins=5111`) chiếm tỷ trọng đáng kể (~11.1s overhead trên cụm so với ~5.5s trên local); (2) Với tập nhỏ hơn nữa (vài nghìn dòng), chế độ cluster thậm chí **chậm hơn `local[*]`** — cụm chỉ phát huy ưu thế rõ rệt khi khối lượng tính toán/dữ liệu lớn hơn nhiều chi phí mạng và điều phối.
