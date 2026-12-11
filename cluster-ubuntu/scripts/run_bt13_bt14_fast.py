#!/usr/bin/env python3
"""Buoi 05 - Fast standalone run for BT14 (Feature Importances), BT17 (Save/Load), and BT13 (CrossValidator with maxMemoryInMB=1024)."""
import os
import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator

RES = sys.argv[1]
DATA_CSV = "/opt/spark/data/amazon_metadata.csv"


def write_txt(name, content):
    with open(os.path.join(RES, name), "w", encoding="utf-8") as f:
        f.write(content.strip() + "\n")
    print(f"[DONE] {name}", flush=True)


spark = (
    SparkSession.builder
    .appName("Buoi05_BT14_BT13_Fast")
    .master("local[*]")
    .config("spark.driver.memory", "6g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

df = spark.read.option("header", True).option("inferSchema", True).csv(DATA_CSV)
df = df.select("price", "salesRank", "brand", "categories").na.drop()
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

prep = Pipeline(stages=[
    StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
]).fit(train_df)

train = prep.transform(train_df).select("price", "salesRank", "brandIndex", "features", "label").cache()
test = prep.transform(test_df).select("price", "salesRank", "brandIndex", "features", "label").cache()
_ = train.count()
max_bins = max(32, train_df.select("brand").distinct().count() + 1)

acc_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
f1_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")

# ================= BT14 FIRST (fast, ~1.5 min) =================
m_rf_full = RandomForestClassifier(
    labelCol="label", featuresCol="features", numTrees=20, maxBins=max_bins, maxMemoryInMB=1024, seed=42
).fit(train)
acc_rf_full = acc_eval.evaluate(m_rf_full.transform(test))
imps = m_rf_full.featureImportances.toArray().tolist()
feat_names = ["price", "salesRank", "brandIndex"]

bt14_lines = [
    "=== BT14: Muc do quan trong cua dac trung (model_rf.featureImportances) ===",
    f"Raw SparseVector: {m_rf_full.featureImportances}",
    "Feature,Importance,Pct",
]
for fn, val in zip(feat_names, imps):
    bt14_lines.append(f"{fn},{val:.6f},{val*100:.2f}%")

bt14_lines.extend([
    "",
    "=== Thuc nghiem loai lan luot tung dac trung (Ablation Study) ===",
    "Tap_dac_trung,Dac_trung_bi_loai,Accuracy,DeltaAcc",
    f"price + salesRank + brandIndex,Khong loai,{acc_rf_full:.4f},0.0000",
])
for drop_col in feat_names:
    keep_cols = [c for c in feat_names if c != drop_col]
    va = VectorAssembler(inputCols=keep_cols, outputCol="feat_sub")
    tr_sub = va.transform(train.drop("features")).select(F.col("feat_sub").alias("features"), "label")
    te_sub = va.transform(test.drop("features")).select(F.col("feat_sub").alias("features"), "label")
    mb_sub = max_bins if "brandIndex" in keep_cols else 32
    m_sub = RandomForestClassifier(
        labelCol="label", featuresCol="features", numTrees=20, maxBins=mb_sub, maxMemoryInMB=1024, seed=42
    ).fit(tr_sub)
    a_sub = acc_eval.evaluate(m_sub.transform(te_sub))
    bt14_lines.append(f"{' + '.join(keep_cols)},{drop_col},{a_sub:.4f},{a_sub - acc_rf_full:+.4f}")

write_txt("bt14_output.txt", "\n".join(bt14_lines))

# ================= BT13 (CrossValidator 3-fold; lay mau 25% tap train theo Muc D PDF khi maxBins lon) =================
train_cv_raw = train_df.sample(withReplacement=False, fraction=0.25, seed=42)
prep_cv = Pipeline(stages=[
    StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
]).fit(train_cv_raw)
train_cv = prep_cv.transform(train_cv_raw).select("features", "label").cache()
test_cv = prep_cv.transform(test_df).select("features", "label").cache()
n_cv = train_cv.count()
mb_cv = max(32, train_cv_raw.select("brand").distinct().count() + 1)

rf_cv = RandomForestClassifier(
    labelCol="label", featuresCol="features", maxBins=mb_cv, maxMemoryInMB=1024, seed=42
)
grid = (
    ParamGridBuilder()
    .addGrid(rf_cv.numTrees, [20, 50])
    .addGrid(rf_cv.maxDepth, [5, 10])
    .build()
)
cv = CrossValidator(
    estimator=rf_cv,
    estimatorParamMaps=grid,
    evaluator=acc_eval,
    numFolds=3,
    seed=42,
    parallelism=1,
)
t0 = time.perf_counter()
cv_model = cv.fit(train_cv)
cv_sec = time.perf_counter() - t0
best_m = cv_model.bestModel
best_acc_test = acc_eval.evaluate(best_m.transform(test_cv))
best_f1_test = f1_eval.evaluate(best_m.transform(test_cv))

bt13_lines = [
    "=== BT13: Tinh chinh sieu tham so RandomForest bang CrossValidator (numFolds=3) ===",
    f"Tap train CV (lay mau 25% theo khuyen nghi Muc D PDF de tranh qua tai maxBins): {n_cv:,} dong | maxBins={mb_cv}",
    f"Tong so to hop luoi: {len(grid)} | Tong so lan huan luyen: {len(grid)*3 + 1} (3 folds x 4 + 1 refit)",
    f"Thoi gian chay CrossValidator: {cv_sec:.2f} giay",
    "",
    "Ket qua trung binh 3-fold (cvModel.avgMetrics):",
    "ComboIdx,numTrees,maxDepth,AvgCVAccuracy",
]
for idx, (pmap, metric) in enumerate(zip(grid, cv_model.avgMetrics)):
    bt13_lines.append(f"{idx},{pmap[rf_cv.numTrees]},{pmap[rf_cv.maxDepth]},{metric:.4f}")

bt13_lines.extend([
    "",
    "Tham so mo hinh tot nhat (bestModel):",
    f"  numTrees = {best_m.getNumTrees}",
    f"  maxDepth = {best_m.getOrDefault('maxDepth')}",
    f"  maxBins  = {best_m.getOrDefault('maxBins')}",
    f"Accuracy tren tap test: {best_acc_test:.4f} | F1: {best_f1_test:.4f}",
])
write_txt("bt13_output.txt", "\n".join(bt13_lines))

spark.stop()
