#!/usr/bin/env python3
"""Buoi 05 - BT11 (Data leakage), BT12 (Binary GBT), BT13 (CrossValidator), BT14 (Feature Importances)."""
import csv
import os
import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import (
    DecisionTreeClassifier, RandomForestClassifier, LogisticRegression, GBTClassifier
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator

RES = sys.argv[1]
CSV_DIR = os.path.join(RES, "csv")
os.makedirs(CSV_DIR, exist_ok=True)
DATA_CSV = "/opt/spark/data/amazon_metadata.csv"


def write_txt(name, content):
    with open(os.path.join(RES, name), "w", encoding="utf-8") as f:
        f.write(content.strip() + "\n")
    print(f"[DONE] {name}")


spark = (
    SparkSession.builder
    .appName("Buoi05_BT11_to_BT14")
    .master("local[*]")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

df = spark.read.option("header", True).option("inferSchema", True).csv(DATA_CSV)
df = df.select("price", "salesRank", "brand", "categories").na.drop().cache()

acc_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
f1_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")
auc_eval = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")

# ================= BT11: Do anh huong cua ro ri thong tin khi tien xu ly =================
# (a) Cach sai: fit Pipeline tien xu ly tren toan bo df, bien doi roi moi chia train/test
max_bins_all = max(32, df.select("brand").distinct().count() + 1)
prep_leak = Pipeline(stages=[
    StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
]).fit(df)
df_leaked = prep_leak.transform(df)
tr_leak, te_leak = df_leaked.randomSplit([0.8, 0.2], seed=42)
m_leak = RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=20, maxBins=max_bins_all, seed=42).fit(tr_leak)
p_leak = m_leak.transform(te_leak)
acc_leak = acc_eval.evaluate(p_leak)
f1_leak = f1_eval.evaluate(p_leak)

# (b) Cach dung: chia train/test truoc, dat StringIndexer + VectorAssembler + RF vao cung Pipeline
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
max_bins = max(32, train_df.select("brand").distinct().count() + 1)
full_pipe = Pipeline(stages=[
    StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
    RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=20, maxBins=max_bins, seed=42),
])
m_clean = full_pipe.fit(train_df)
p_clean = m_clean.transform(test_df)
acc_clean = acc_eval.evaluate(p_clean)
f1_clean = f1_eval.evaluate(p_clean)

# (c) Dem so dong test co thuong hieu chua gap o train & kiem tra chi so handleInvalid="keep"
train_brands = train_df.select("brand").distinct()
unseen_test_rows = test_df.join(train_brands, on="brand", how="left_anti").count()
total_test_rows = test_df.count()
n_train_brands = train_brands.count()
unseen_idx_cnt = p_clean.filter(F.col("brandIndex") == float(n_train_brands)).count()

bt11_txt = (
    "=== BT11: Thuc nghiem doi chung ro ri du lieu (Data Leakage, seed=42) ===\n"
    "Phuong_phap,TrainCount,TestCount,Accuracy,F1\n"
    f"(a) Cach sai (fit tren toan bo df -> split),{tr_leak.count()},{te_leak.count()},{acc_leak:.4f},{f1_leak:.4f}\n"
    f"(b) Cach dung (split -> fit Pipeline tren train),{train_df.count()},{p_clean.count()},{acc_clean:.4f},{f1_clean:.4f}\n"
    f"\nChenh lech (Sai - Dung): Accuracy {(acc_leak - acc_clean)*100:+.2f} diem %, F1 {(f1_leak - f1_clean)*100:+.2f} diem %\n"
    f"So thuong hieu rieng biet o train: {n_train_brands}\n"
    f"So dong test co thuong hieu chua gap o train: {unseen_test_rows}/{total_test_rows} ({100.0*unseen_test_rows/total_test_rows:.2f}%)\n"
    f"So dong test duoc handleInvalid='keep' gan vao nhom rieng brandIndex={n_train_brands}.0: {unseen_idx_cnt}\n"
)
write_txt("bt11_output.txt", bt11_txt)


spark.stop()
