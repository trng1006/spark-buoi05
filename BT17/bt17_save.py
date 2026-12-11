#!/usr/bin/env python3
"""BT17 (Chuong trinh 1): Huan luyen va luu mo hinh Random Forest bang model.write().overwrite().save('rf_model')."""
import sys
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier

model_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/rf_model"
test_parquet = sys.argv[2] if len(sys.argv) > 2 else "/tmp/bt17_test_df"

spark = (
    SparkSession.builder
    .appName("BT17_Save_RF_Model")
    .master("local[*]")
    .config("spark.driver.memory", "3g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

df = spark.read.option("header", True).option("inferSchema", True).csv("/opt/spark/data/amazon_metadata.csv")
df = df.select("price", "salesRank", "brand", "categories").na.drop()
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

prep = Pipeline(stages=[
    StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
]).fit(train_df)

train = prep.transform(train_df).select("features", "label")
test = prep.transform(test_df).select("features", "label")
max_bins = max(32, train_df.select("brand").distinct().count() + 1)

model = RandomForestClassifier(
    labelCol="label", featuresCol="features", numTrees=20, maxBins=max_bins, seed=42
).fit(train)

model.write().overwrite().save(model_dir)
test.limit(10).write.mode("overwrite").parquet(test_parquet)
print(f"[BT17 SAVE] Da luu RandomForestClassificationModel tai: {model_dir}")
print(f"[BT17 SAVE] numTrees={model.getNumTrees}, numClasses={model.numClasses}, numFeatures={model.numFeatures}")

spark.stop()
