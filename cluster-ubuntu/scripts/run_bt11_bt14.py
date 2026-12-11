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

# ================= BT12: Bai toan nhi phan cho GBT (price >= median) =================
# (a) Tinh trung vi price tren train_df bang approxQuantile (tranh ro ri thong ke)
median_price = train_df.approxQuantile("price", [0.5], 0.001)[0]
tr_bin_raw = train_df.withColumn("label", F.when(F.col("price") >= median_price, 1.0).otherwise(0.0))
te_bin_raw = test_df.withColumn("label", F.when(F.col("price") >= median_price, 1.0).otherwise(0.0))

# (b) Loai price khoi features de tranh ro ri nhan (chi dung salesRank, brandIndex)
prep_bin = Pipeline(stages=[
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["salesRank", "brandIndex"], outputCol="features"),
]).fit(tr_bin_raw)
tr_bin = prep_bin.transform(tr_bin_raw).select("features", "label").cache()
te_bin = prep_bin.transform(te_bin_raw).select("features", "label").cache()

bin_models = [
    ("Decision Tree", DecisionTreeClassifier(labelCol="label", featuresCol="features", maxBins=max_bins, seed=42)),
    ("Random Forest (20 trees)", RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=20, maxBins=max_bins, seed=42)),
    ("Logistic Regression", LogisticRegression(labelCol="label", featuresCol="features", maxIter=30)),
    ("Gradient Boosted Trees", GBTClassifier(labelCol="label", featuresCol="features", maxIter=15, maxBins=max_bins, seed=42)),
]

bt12_lines = [
    "=== BT12: Bai toan phan loai nhi phan cho GBT (label=1 neu price >= median, loai price khoi features) ===",
    f"Gia tri trung vi price (approxQuantile tren train): {median_price:.2f}",
    f"Phan bo nhan train: label=1 -> {tr_bin.filter('label=1').count():,}, label=0 -> {tr_bin.filter('label=0').count():,}",
    "",
    "Model,AreaUnderROC,Accuracy,F1,TrainTimeSec",
]
with open(os.path.join(CSV_DIR, "bt12_binary_models.csv"), "w", newline="", encoding="utf-8") as cf:
    cw = csv.writer(cf)
    cw.writerow(["Model", "AreaUnderROC", "Accuracy", "F1", "TrainTimeSec"])
    for name, clf in bin_models:
        t0 = time.perf_counter()
        m = clf.fit(tr_bin)
        sec = time.perf_counter() - t0
        p = m.transform(te_bin)
        auc = auc_eval.evaluate(p)
        acc = acc_eval.evaluate(p)
        f1 = f1_eval.evaluate(p)
        bt12_lines.append(f"{name},{auc:.4f},{acc:.4f},{f1:.4f},{sec:.2f}")
        cw.writerow([name, f"{auc:.4f}", f"{acc:.4f}", f"{f1:.4f}", f"{sec:.2f}"])
write_txt("bt12_output.txt", "\n".join(bt12_lines))

tr_bin.unpersist()
te_bin.unpersist()

# Chuan bi train/test da bien doi cho BT13 & BT14
prep_c3 = Pipeline(stages=[
    StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
]).fit(train_df)
train = prep_c3.transform(train_df).select("price", "salesRank", "brandIndex", "features", "label").cache()
test = prep_c3.transform(test_df).select("price", "salesRank", "brandIndex", "features", "label").cache()

# ================= BT13: Tinh chinh sieu tham so bang CrossValidator (3 folds) =================
rf_cv = RandomForestClassifier(labelCol="label", featuresCol="features", maxBins=max_bins, seed=42)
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
    parallelism=2,
)
t0 = time.perf_counter()
cv_model = cv.fit(train)
cv_sec = time.perf_counter() - t0
best_m = cv_model.bestModel
best_acc_test = acc_eval.evaluate(best_m.transform(test))
best_f1_test = f1_eval.evaluate(best_m.transform(test))

bt13_lines = [
    "=== BT13: Tinh chinh sieu tham so RandomForest bang CrossValidator (numFolds=3) ===",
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

# ================= BT14: Muc do quan trong cua dac trung & loai lan luot =================
m_rf_full = RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=20, maxBins=max_bins, seed=42).fit(train)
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
    m_sub = RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=20, maxBins=mb_sub, seed=42).fit(tr_sub)
    a_sub = acc_eval.evaluate(m_sub.transform(te_sub))
    bt14_lines.append(f"{' + '.join(keep_cols)},{drop_col},{a_sub:.4f},{a_sub - acc_rf_full:+.4f}")

write_txt("bt14_output.txt", "\n".join(bt14_lines))
spark.stop()
