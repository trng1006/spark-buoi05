#!/usr/bin/env python3
"""BT20: Chay toan bo quy trinh tren cum Master-Worker (2 worker) va giu UI (:8080/:4040) de chup anh that."""
import os
import time
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler, OneHotEncoder, StandardScaler
from pyspark.ml.classification import DecisionTreeClassifier, RandomForestClassifier, LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

hold_sec = int(os.environ.get("SPARK_UI_HOLD_SECONDS", "25"))
t0 = time.perf_counter()

spark = (
    SparkSession.builder
    .appName("AmazonMetadataCluster_BT20")
    .master("spark://spark-master:7077")
    .config("spark.executor.memory", "2g")
    .config("spark.executor.cores", "2")
    .config("spark.driver.memory", "3g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

df = spark.read.option("header", True).option("inferSchema", True).csv("file:///opt/spark/data/amazon_metadata.csv")
df = df.select("price", "salesRank", "brand", "categories").na.drop()
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

prep = Pipeline(stages=[
    StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
]).fit(train_df)

train = prep.transform(train_df).cache()
test = prep.transform(test_df).cache()
max_bins = max(32, train_df.select("brand").distinct().count() + 1)
ev_acc = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy")
ev_f1 = MulticlassClassificationEvaluator(labelCol="label", metricName="f1")

m_dt = DecisionTreeClassifier(labelCol="label", featuresCol="features", maxBins=max_bins, seed=42).fit(train)
m_rf = RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=20, maxBins=max_bins, seed=42).fit(train)
m_lr = LogisticRegression(labelCol="label", featuresCol="features", maxIter=20).fit(train)

lr_pipe = Pipeline(stages=[
    StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    OneHotEncoder(inputCols=["brandIndex"], outputCols=["brandVec"]),
    VectorAssembler(inputCols=["price", "salesRank"], outputCol="numRaw"),
    StandardScaler(inputCol="numRaw", outputCol="numZ", withMean=True, withStd=True),
    VectorAssembler(inputCols=["numZ", "brandVec"], outputCol="features"),
    LogisticRegression(labelCol="label", featuresCol="features", maxIter=50),
]).fit(train_df)

acc_dt, f1_dt = ev_acc.evaluate(m_dt.transform(test)), ev_f1.evaluate(m_dt.transform(test))
acc_rf, f1_rf = ev_acc.evaluate(m_rf.transform(test)), ev_f1.evaluate(m_rf.transform(test))
acc_lr, f1_lr = ev_acc.evaluate(m_lr.transform(test)), ev_f1.evaluate(m_lr.transform(test))
acc_lr2, f1_lr2 = ev_acc.evaluate(lr_pipe.transform(test_df)), ev_f1.evaluate(lr_pipe.transform(test_df))
elapsed = time.perf_counter() - t0

print("=== BT20: Thong tin ung dung chay tren cum Spark Master-Worker (2 Worker) ===")
print(f"Application Name:  {spark.sparkContext.appName}")
print(f"Application ID:    {spark.sparkContext.applicationId}")
print(f"Master URL:        {spark.sparkContext.master}")
print(f"Default Parallelism (total cores): {spark.sparkContext.defaultParallelism}")
print(f"Executor Memory:   {spark.conf.get('spark.executor.memory')} | Executor Cores: {spark.conf.get('spark.executor.cores')}")
print(f"Decision Tree:     acc={acc_dt:.4f}, f1={f1_dt:.4f}")
print(f"Random Forest:     acc={acc_rf:.4f}, f1={f1_rf:.4f}")
print(f"Logistic Reg raw:  acc={acc_lr:.4f}, f1={f1_lr:.4f}")
print(f"Logistic Reg Z+OH: acc={acc_lr2:.4f}, f1={f1_lr2:.4f}")
print(f"Total Pipeline Elapsed (before UI hold): {elapsed:.2f}s")
print(f"UI_READY_FOR_SCREENSHOT (holding {hold_sec}s)...", flush=True)

with open("/tmp/bt20_ready.flag", "w") as f:
    f.write("ready\n")

time.sleep(hold_sec)
spark.stop()
