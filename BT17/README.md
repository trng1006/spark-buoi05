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

![Minh chứng BT17: Lưu mô hình ở bt17_save.py và nạp lại dự đoán ở bt17_load.py](bt17_1.png)

*Minh chứng BT17: Lưu mô hình ở bt17_save.py và nạp lại dự đoán ở bt17_load.py*

## 4. Nhận xét ngắn
- Thư mục `rf_model` lưu trữ chuẩn định dạng Parquet + JSON của Spark MLlib (`metadata`, `data`, `treesMetadata`), cho phép tách biệt hoàn toàn pha huấn luyện (offline training) và pha suy luận (batch/online inference) giữa các tiến trình Spark độc lập.
