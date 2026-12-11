#!/usr/bin/env python3
"""Muc C.4 & BT16: Huan luyen mo hinh Random Forest o che do local."""
import os
import time
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

num_trees = int(os.environ.get("NUM_TREES", "100"))
csv_path = os.environ.get("AMAZON_CSV", "amazon_metadata.csv")

t0 = time.perf_counter()

spark = (
    SparkSession.builder
    .appName(f"MLlib-local-trees{num_trees}")
    .master("local[*]")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

df = spark.read.option("header", True).option("inferSchema", True).csv(csv_path)
df = df.select("price", "salesRank", "brand", "categories").na.drop()

train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
prep = Pipeline(stages=[
    StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
]).fit(train_df)

train = prep.transform(train_df).select("features", "label").cache()
test = prep.transform(test_df).select("features", "label")

max_bins = max(32, train_df.select("brand").distinct().count() + 1)
t_fit0 = time.perf_counter()
model = RandomForestClassifier(
    labelCol="label",
    featuresCol="features",
    numTrees=num_trees,
    maxBins=max_bins,
    seed=42,
).fit(train)
fit_sec = time.perf_counter() - t_fit0

pred = model.transform(test)
evaluator = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy")
acc = evaluator.evaluate(pred)
total_sec = time.perf_counter() - t0

print(f"numTrees={num_trees} | maxBins={max_bins} | Accuracy: {acc:.4f} | FitSec: {fit_sec:.2f} | TotalSec: {total_sec:.2f}")

spark.stop()
