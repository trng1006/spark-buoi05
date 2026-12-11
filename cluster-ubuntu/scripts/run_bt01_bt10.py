#!/usr/bin/env python3
"""Buoi 05 - Chay BT01 den BT10 tren du lieu Amazon Metadata (che do local[*])."""
import csv
import io
import os
import sys
import time
from contextlib import redirect_stdout
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler
from pyspark.ml.classification import DecisionTreeClassifier, RandomForestClassifier, LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

RES = sys.argv[1]
CSV_DIR = os.path.join(RES, "csv")
os.makedirs(CSV_DIR, exist_ok=True)
DATA_CSV = "/opt/spark/data/amazon_metadata.csv"


def write_txt(name, content):
    with open(os.path.join(RES, name), "w", encoding="utf-8") as f:
        f.write(content.strip() + "\n")
    print(f"[DONE] {name}")


def capture_show(fn):
    buf = io.StringIO()
    with redirect_stdout(buf):
        fn()
    return buf.getvalue()


spark = (
    SparkSession.builder
    .appName("Buoi05_BT01_to_BT10")
    .master("local[*]")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

# ================= BT01: Doc du lieu va danh gia du lieu thieu =================
df_raw = spark.read.option("header", True).option("inferSchema", True).csv(DATA_CSV)
n_before = df_raw.count()
df_sel = df_raw.select("price", "salesRank", "brand", "categories")
df = df_sel.na.drop().cache()
n_after = df.count()
dropped = n_before - n_after
drop_pct = 100.0 * dropped / n_before if n_before else 0.0

schema_str = capture_show(lambda: df_raw.printSchema())
bt01_txt = (
    "=== BT01: Doc amazon_metadata.csv (local[*]) & Danh gia du lieu thieu ===\n"
    f"Schema:\n{schema_str}\n"
    f"So dong truoc na.drop(): {n_before:,}\n"
    f"So dong sau na.drop():   {n_after:,}\n"
    f"So dong bi loai:         {dropped:,} ({drop_pct:.4f}%)\n"
)
write_txt("bt01_output.txt", bt01_txt)

# ================= BT02: Thong ke mo ta =================
desc_str = capture_show(lambda: df.select("price", "salesRank").describe().show())
summ_str = capture_show(lambda: df.select("price", "salesRank").summary().show())
anom = df.agg(
    F.sum(F.when(F.col("price") < 0, 1).otherwise(0)).alias("price_neg"),
    F.sum(F.when(F.col("price") == 0, 1).otherwise(0)).alias("price_zero"),
    F.sum(F.when(F.col("price") > 10000, 1).otherwise(0)).alias("price_gt10k"),
    F.sum(F.when(F.col("salesRank") <= 0, 1).otherwise(0)).alias("rank_le0"),
    F.sum(F.when(F.col("salesRank") > 1000000, 1).otherwise(0)).alias("rank_gt1m"),
).collect()[0]
bt02_txt = (
    "=== BT02: Thong ke mo ta cho price va salesRank ===\n"
    f"-- describe() --\n{desc_str}\n"
    f"-- summary() --\n{summ_str}\n"
    "-- Kiem tra gia tri bat thuong --\n"
    f"price < 0: {anom['price_neg']} | price == 0: {anom['price_zero']} | price > 10,000: {anom['price_gt10k']}\n"
    f"salesRank <= 0: {anom['rank_le0']} | salesRank > 1,000,000: {anom['rank_gt1m']}\n"
)
write_txt("bt02_output.txt", bt02_txt)

# ================= BT03: Phan bo lop =================
n_cat = df.select("categories").distinct().count()
n_brand = df.select("brand").distinct().count()
top10_cat = df.groupBy("categories").count().orderBy(F.col("count").desc()).limit(10).collect()
bt03_lines = [
    "=== BT03: Phan bo lop (categories va brand) ===",
    f"So gia tri khac nhau cua categories: {n_cat}",
    f"So gia tri khac nhau cua brand:      {n_brand}",
    "",
    "Top 10 danh muc (categories) pho bien nhat:",
    "Rank,Category,Count,Pct",
]
for i, r in enumerate(top10_cat, 1):
    pct = 100.0 * r["count"] / n_after
    bt03_lines.append(f"{i},{r['categories']},{r['count']},{pct:.2f}%")
write_txt("bt03_output.txt", "\n".join(bt03_lines))

# Chuan bi chung cho BT04-BT10 (seed=42)
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
prep = Pipeline(stages=[
    StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
]).fit(train_df)
train = prep.transform(train_df).cache()
test = prep.transform(test_df).cache()
max_bins = max(32, train_df.select("brand").distinct().count() + 1)

acc_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
f1_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")
prec_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedPrecision")
rec_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedRecall")

model_dt_full = DecisionTreeClassifier(labelCol="label", featuresCol="features", maxBins=max_bins, seed=42).fit(train)
pred_dt_full = model_dt_full.transform(test).cache()
acc_dt_full = acc_eval.evaluate(pred_dt_full)

# ================= BT04: Giam so lop (Top 5 categories) =================
top5_names = [r["categories"] for r in top10_cat[:5]]
df5 = df.filter(F.col("categories").isin(top5_names))
tr5_raw, te5_raw = df5.randomSplit([0.8, 0.2], seed=42)
prep5 = Pipeline(stages=[
    StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
]).fit(tr5_raw)
tr5 = prep5.transform(tr5_raw).cache()
te5 = prep5.transform(te5_raw)
mb5 = max(32, tr5_raw.select("brand").distinct().count() + 1)
m_dt5 = DecisionTreeClassifier(labelCol="label", featuresCol="features", maxBins=mb5, seed=42).fit(tr5)
p_dt5 = m_dt5.transform(te5)
acc_dt5 = acc_eval.evaluate(p_dt5)
f1_dt5 = f1_eval.evaluate(p_dt5)

bt04_txt = (
    "=== BT04: Giam so lop xuong 5 danh muc pho bien nhat (seed=42) ===\n"
    f"Top 5 categories: {top5_names}\n"
    f"So dong toan bo ({n_cat} lop): {n_after:,} | Top 5 lop: {df5.count():,}\n"
    f"Decision Tree (Toan bo {n_cat} lop) Accuracy: {acc_dt_full:.4f}\n"
    f"Decision Tree (Top 5 lop) Accuracy:           {acc_dt5:.4f} | F1: {f1_dt5:.4f}\n"
    f"Chenh lech Accuracy: {(acc_dt5 - acc_dt_full)*100:+.2f} diem %\n"
)
write_txt("bt04_output.txt", bt04_txt)

# ================= BT05: Khao sat maxDepth = 3, 5, 10 =================
bt05_lines = ["=== BT05: Khao sat maxDepth cua Decision Tree (seed=42) ===", "maxDepth,TrainAcc,TestAcc,Gap,TimeSec"]
for d in [3, 5, 10]:
    t0 = time.perf_counter()
    m = DecisionTreeClassifier(labelCol="label", featuresCol="features", maxDepth=d, maxBins=max_bins, seed=42).fit(train)
    sec = time.perf_counter() - t0
    tr_acc = acc_eval.evaluate(m.transform(train))
    te_acc = acc_eval.evaluate(m.transform(test))
    bt05_lines.append(f"{d},{tr_acc:.4f},{te_acc:.4f},{tr_acc - te_acc:+.4f},{sec:.2f}")
write_txt("bt05_output.txt", "\n".join(bt05_lines))

# ================= BT06: Cac do do phan loai khac (DT & RF) =================
model_rf20 = RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=20, maxBins=max_bins, seed=42).fit(train)
pred_rf20 = model_rf20.transform(test).cache()

bt06_lines = ["=== BT06: So sanh cac do do phan loai (Decision Tree vs Random Forest) ===", "Model,Accuracy,F1,WeightedPrecision,WeightedRecall"]
for name, pred in [("Decision Tree", pred_dt_full), ("Random Forest (20 trees)", pred_rf20)]:
    bt06_lines.append(
        f"{name},{acc_eval.evaluate(pred):.4f},{f1_eval.evaluate(pred):.4f},"
        f"{prec_eval.evaluate(pred):.4f},{rec_eval.evaluate(pred):.4f}"
    )
write_txt("bt06_output.txt", "\n".join(bt06_lines))

# ================= BT07: Ma tran nham lan (Decision Tree) =================
labels_list = prep.stages[0].labels
cm_str = capture_show(lambda: pred_dt_full.groupBy("label", "prediction").count().orderBy("label", "prediction").show(50))
mis = (
    pred_dt_full.filter(F.col("label") != F.col("prediction"))
    .groupBy("label", "prediction").count()
    .orderBy(F.col("count").desc()).limit(5).collect()
)
bt07_lines = ["=== BT07: Ma tran nham lan rut gon (Decision Tree) ===", "Anh xa chi so -> ten lop (Top 10):"]
for idx, lbl in enumerate(labels_list[:10]):
    bt07_lines.append(f"  {idx}.0 -> {lbl}")
bt07_lines.append("\nBang groupBy('label', 'prediction').count():\n" + cm_str)
bt07_lines.append("Top 5 cap lop bi nham lan nhieu nhat (label != prediction):")
for r in mis:
    l_name = labels_list[int(r["label"])] if int(r["label"]) < len(labels_list) else str(r["label"])
    p_name = labels_list[int(r["prediction"])] if int(r["prediction"]) < len(labels_list) else str(r["prediction"])
    bt07_lines.append(f"  Thuc te={int(r['label'])} ({l_name}) -> Du doan={int(r['prediction'])} ({p_name}): {r['count']} mau")
write_txt("bt07_output.txt", "\n".join(bt07_lines))

# ================= BT08: Khao sat numTrees = 10, 20, 50 =================
bt08_lines = ["=== BT08: Khao sat numTrees cua Random Forest (seed=42) ===", "numTrees,Accuracy,F1,TrainTimeSec"]
with open(os.path.join(CSV_DIR, "bt08_numtrees.csv"), "w", newline="", encoding="utf-8") as cf:
    cw = csv.writer(cf)
    cw.writerow(["numTrees", "Accuracy", "F1", "TrainTimeSec"])
    for nt in [10, 20, 50]:
        t0 = time.perf_counter()
        m = RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=nt, maxBins=max_bins, seed=42).fit(train)
        sec = time.perf_counter() - t0
        p = m.transform(test)
        a = acc_eval.evaluate(p)
        f1 = f1_eval.evaluate(p)
        bt08_lines.append(f"{nt},{a:.4f},{f1:.4f},{sec:.2f}")
        cw.writerow([nt, f"{a:.4f}", f"{f1:.4f}", f"{sec:.2f}"])
write_txt("bt08_output.txt", "\n".join(bt08_lines))

# ================= BT09: Chuan hoa dac trung (StandardScaler voi Logistic Regression) =================
scaler = StandardScaler(inputCol="features", outputCol="scaledFeatures", withStd=True, withMean=False).fit(train)
tr_sc = scaler.transform(train).cache()
te_sc = scaler.transform(test)

t0 = time.perf_counter()
m_lr_raw = LogisticRegression(labelCol="label", featuresCol="features", maxIter=50).fit(tr_sc)
t_raw = time.perf_counter() - t0
acc_raw = acc_eval.evaluate(m_lr_raw.transform(te_sc))
it_raw = m_lr_raw.summary.totalIterations

t0 = time.perf_counter()
m_lr_sc = LogisticRegression(labelCol="label", featuresCol="scaledFeatures", maxIter=50).fit(tr_sc)
t_sc = time.perf_counter() - t0
acc_sc = acc_eval.evaluate(m_lr_sc.transform(te_sc))
it_sc = m_lr_sc.summary.totalIterations

bt09_txt = (
    "=== BT09: So sanh Logistic Regression truoc va sau StandardScaler (withStd=True, withMean=False) ===\n"
    "FeatureCol,Accuracy,TotalIterations,TrainTimeSec\n"
    f"features (chua chuan hoa),{acc_raw:.4f},{it_raw},{t_raw:.2f}\n"
    f"scaledFeatures (da chuan hoa),{acc_sc:.4f},{it_sc},{t_sc:.2f}\n"
)
write_txt("bt09_output.txt", bt09_txt)

# ================= BT10: Tinh on dinh cua ket qua (3 seed: 42, 7, 2024) =================
bt10_lines = ["=== BT10: Tinh on dinh cua Random Forest (numTrees=20) theo 3 seed ===", "Seed,TrainCount,TestCount,Accuracy,F1"]
accs = []
for s in [42, 7, 2024]:
    tr_s, te_s = df.randomSplit([0.8, 0.2], seed=s)
    pr_s = Pipeline(stages=[
        StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
        StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
        VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
    ]).fit(tr_s)
    tr_t = pr_s.transform(tr_s)
    te_t = pr_s.transform(te_s)
    mb_s = max(32, tr_s.select("brand").distinct().count() + 1)
    m_s = RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=20, maxBins=mb_s, seed=s).fit(tr_t)
    p_s = m_s.transform(te_t)
    a_s = acc_eval.evaluate(p_s)
    f_s = f1_eval.evaluate(p_s)
    accs.append(a_s)
    bt10_lines.append(f"{s},{tr_t.count()},{te_t.count()},{a_s:.4f},{f_s:.4f}")

mean_a = sum(accs) / len(accs)
spread = max(accs) - min(accs)
bt10_lines.append(f"\nTrung binh Accuracy: {mean_a:.4f} | Bien do dao dong (max-min): {spread:.4f}")
write_txt("bt10_output.txt", "\n".join(bt10_lines))

spark.stop()
