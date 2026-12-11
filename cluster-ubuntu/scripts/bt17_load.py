#!/usr/bin/env python3
"""BT17 (Chuong trinh 2): Nap lai mo hinh RandomForestClassificationModel.load('rf_model') va du doan 10 dong dau tap test."""
import sys
from pyspark.sql import SparkSession
from pyspark.ml.classification import RandomForestClassificationModel

model_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/rf_model"
test_parquet = sys.argv[2] if len(sys.argv) > 2 else "/tmp/bt17_test_df"

spark = (
    SparkSession.builder
    .appName("BT17_Load_RF_Model")
    .master("local[*]")
    .config("spark.driver.memory", "2g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

loaded_model = RandomForestClassificationModel.load(model_dir)
test_10 = spark.read.parquet(test_parquet)
pred_10 = loaded_model.transform(test_10)

print(f"[BT17 LOAD] Da nap lai mo hinh tu: {model_dir} (numTrees={loaded_model.getNumTrees})")
print("Ket qua du doan 10 dong dau tien cua tap test:")
pred_10.select("label", "prediction").show(10, truncate=False)

spark.stop()
