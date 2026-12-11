#!/usr/bin/env python3
"""Buoi 05 - BT21 (Class weights), BT22 (Median Imputer), BT23 (Price Regression), BT24 (5-seed experiment)."""
import csv
import math
import os
import statistics
import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler, OneHotEncoder, StandardScaler, Imputer
from pyspark.ml.classification import DecisionTreeClassifier, RandomForestClassifier, LogisticRegression
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, RegressionEvaluator

RES = sys.argv[1]
CSV_DIR = os.path.join(RES, "csv")
os.makedirs(CSV_DIR, exist_ok=True)
DATA_CSV = "/opt/spark/data/amazon_metadata.csv"
DATA_MISS_CSV = "/opt/spark/data/amazon_metadata_missing.csv"


def write_txt(name, content):
    with open(os.path.join(RES, name), "w", encoding="utf-8") as f:
        f.write(content.strip() + "\n")
    print(f"[DONE] {name}")


spark = (
    SparkSession.builder
    .appName("Buoi05_BT21_to_BT24")
    .master("local[*]")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

df = spark.read.option("header", True).option("inferSchema", True).csv(DATA_CSV)
df = df.select("price", "salesRank", "brand", "categories").na.drop().cache()
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

acc_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
f1_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")
rec_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedRecall")
prec_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedPrecision")

# ================= BT21: Xu ly mat can bang lop bang weightCol="w" =================
prep21 = Pipeline(stages=[
    StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    OneHotEncoder(inputCols=["brandIndex"], outputCols=["brandVec"]),
    VectorAssembler(inputCols=["price", "salesRank"], outputCol="numRaw"),
    StandardScaler(inputCol="numRaw", outputCol="numZ", withMean=True, withStd=True),
    VectorAssembler(inputCols=["numZ", "brandVec"], outputCol="features"),
]).fit(train_df)

tr21 = prep21.transform(train_df).select("features", "label").cache()
te21 = prep21.transform(test_df).select("features", "label").cache()

total_n = tr21.count()
cls_counts = tr21.groupBy("label").count().collect()
num_cls = len(cls_counts)
w_rows = [(float(r["label"]), float(total_n) / (num_cls * float(r["count"]))) for r in cls_counts]
w_df = spark.createDataFrame(w_rows, ["label", "w"])
tr21_w = tr21.join(w_df, on="label", how="left").cache()

m_lr_now = LogisticRegression(labelCol="label", featuresCol="features", maxIter=50).fit(tr21)
p_lr_now = m_lr_now.transform(te21).cache()
m_lr_w = LogisticRegression(labelCol="label", featuresCol="features", weightCol="w", maxIter=50).fit(tr21_w)
p_lr_w = m_lr_w.transform(te21).cache()

# Tinh macro recall & so lop co recall > 0 de thay tac dong len lop it mau
def macro_recall_and_active(pred_df):
    rows = pred_df.groupBy("label").agg(
        F.count("*").alias("tot"),
        F.sum(F.when(F.col("label") == F.col("prediction"), 1).otherwise(0)).alias("ok"),
    ).collect()
    recalls = [r["ok"] / r["tot"] for r in rows if r["tot"] > 0]
    active = sum(1 for x in recalls if x > 0)
    return (sum(recalls) / len(recalls) if recalls else 0.0), active, len(recalls)

mr_now, act_now, k_te = macro_recall_and_active(p_lr_now)
mr_w, act_w, _ = macro_recall_and_active(p_lr_w)

bt21_lines = [
    "=== BT21: Xu ly mat can bang lop voi trong so w = N / (K * N_c) cho LogisticRegression ===",
    f"Tong mau train N={total_n:,}, So lop K={num_cls} (trong so min={min(x[1] for x in w_rows):.3f}, max={max(x[1] for x in w_rows):.2f})",
    "",
    "Cau_hinh,Accuracy,F1,WeightedPrecision,WeightedRecall,MacroRecall,Lop_duoc_nhan_dien",
    f"Khong trong so,{acc_eval.evaluate(p_lr_now):.4f},{f1_eval.evaluate(p_lr_now):.4f},{prec_eval.evaluate(p_lr_now):.4f},{rec_eval.evaluate(p_lr_now):.4f},{mr_now:.4f},{act_now}/{k_te}",
    f"Co weightCol='w',{acc_eval.evaluate(p_lr_w):.4f},{f1_eval.evaluate(p_lr_w):.4f},{prec_eval.evaluate(p_lr_w):.4f},{rec_eval.evaluate(p_lr_w):.4f},{mr_w:.4f},{act_w}/{k_te}",
]
write_txt("bt21_output.txt", "\n".join(bt21_lines))
tr21.unpersist(); te21.unpersist(); tr21_w.unpersist(); p_lr_now.unpersist(); p_lr_w.unpersist()

# ================= BT22: Dien gia tri khuyet bang Imputer(strategy='median') =================
df_m_raw = spark.read.option("header", True).csv(DATA_MISS_CSV)
df_m = (
    df_m_raw.select(
        F.col("price").cast("double").alias("price"),
        F.col("salesRank").cast("double").alias("salesRank"),
        F.col("brand"),
        F.col("categories"),
    )
    .filter(F.col("categories").isNotNull() & F.col("brand").isNotNull())
    .cache()
)
n_m_total = df_m.count()
n_miss_price = df_m.filter(F.col("price").isNull()).count()
n_miss_rank = df_m.filter(F.col("salesRank").isNull()).count()

# Phuong an A: na.drop()
df_drop = df_m.na.drop()
n_drop_kept = df_drop.count()
tr_d, te_d = df_drop.randomSplit([0.8, 0.2], seed=42)
mb_d = max(32, tr_d.select("brand").distinct().count() + 1)
pipe_d = Pipeline(stages=[
    StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
    RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=20, maxBins=mb_d, seed=42),
]).fit(tr_d)
p_d = pipe_d.transform(te_d)
acc_d, f1_d = acc_eval.evaluate(p_d), f1_eval.evaluate(p_d)

# Phuong an B: Imputer(strategy="median") fit tren tap train
tr_i, te_i = df_m.randomSplit([0.8, 0.2], seed=42)
mb_i = max(32, tr_i.select("brand").distinct().count() + 1)
pipe_i = Pipeline(stages=[
    Imputer(strategy="median", inputCols=["price", "salesRank"], outputCols=["price_imp", "salesRank_imp"]),
    StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["price_imp", "salesRank_imp", "brandIndex"], outputCol="features"),
    RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=20, maxBins=mb_i, seed=42),
]).fit(tr_i)
p_i = pipe_i.transform(te_i)
acc_i, f1_i = acc_eval.evaluate(p_i), f1_eval.evaluate(p_i)
imp_model = pipe_i.stages[0]
surr_str = str(imp_model.surrogateDF.collect())

bt22_txt = (
    "=== BT22: So sanh loai bo dong thieu (na.drop) vs Dien trung vi (Imputer strategy='median') ===\n"
    f"Tong dong co du brand & categories (amazon_metadata_missing.csv): {n_m_total:,}\n"
    f"So dong thieu price: {n_miss_price:,} | So dong thieu salesRank: {n_miss_rank:,}\n"
    f"Gia tri trung vi dien (fit tren train): {surr_str}\n\n"
    "Phuong_phap,So_dong_giu_lai,Ty_le_giu_lai,Accuracy,F1\n"
    f"na.drop() (loai thieu),{n_drop_kept},{100.0*n_drop_kept/n_m_total:.2f}%,{acc_d:.4f},{f1_d:.4f}\n"
    f"Imputer(strategy='median'),{n_m_total},100.00%,{acc_i:.4f},{f1_i:.4f}\n"
)
write_txt("bt22_output.txt", bt22_txt)
df_m.unpersist()

# ================= BT23: Bai toan hoi quy du doan price tu salesRank va brandIndex =================
prep23 = Pipeline(stages=[
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["salesRank", "brandIndex"], outputCol="features"),
]).fit(train_df)
tr23 = prep23.transform(train_df).select(F.col("price").cast("double").alias("label"), "features").cache()
te23 = prep23.transform(test_df).select(F.col("price").cast("double").alias("label"), "features").cache()
max_bins = max(32, train_df.select("brand").distinct().count() + 1)

eval_rmse = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse")
eval_mae = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="mae")
eval_r2 = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="r2")

mean_price_train = tr23.agg(F.avg("label")).collect()[0][0]
pred_base = te23.withColumn("prediction", F.lit(float(mean_price_train)))

m_lin = LinearRegression(labelCol="label", featuresCol="features", maxIter=50).fit(tr23)
pred_lin = m_lin.transform(te23)

m_rfr = RandomForestRegressor(labelCol="label", featuresCol="features", numTrees=20, maxBins=max_bins, seed=42).fit(tr23)
pred_rfr = m_rfr.transform(te23)

bt23_lines = [
    "=== BT23: Bai toan hoi quy du doan price tu salesRank va brandIndex ===",
    f"Gia trung binh tap train (mo hinh co so Baseline): {mean_price_train:.2f}",
    "",
    "Model,RMSE,MAE,R2",
]
for name, pr in [("Baseline (Mean Train Price)", pred_base), ("LinearRegression", pred_lin), ("RandomForestRegressor (20 trees)", pred_rfr)]:
    bt23_lines.append(f"{name},{eval_rmse.evaluate(pr):.4f},{eval_mae.evaluate(pr):.4f},{eval_r2.evaluate(pr):.4f}")
write_txt("bt23_output.txt", "\n".join(bt23_lines))
tr23.unpersist(); te23.unpersist()

# ================= BT24: Thiet ke thi nghiem lap lai (5 seeds x 3 mo hinh) =================
seeds = [42, 7, 2024, 123, 999]
res_24 = {"Decision Tree": [], "Random Forest": [], "Logistic Regression": []}

for s in seeds:
    tr_s, te_s = df.randomSplit([0.8, 0.2], seed=s)
    pr_s = Pipeline(stages=[
        StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
        StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
        VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
    ]).fit(tr_s)
    tr_t = pr_s.transform(tr_s).select("features", "label").cache()
    te_t = pr_s.transform(te_s).select("features", "label").cache()
    mb_s = max(32, tr_s.select("brand").distinct().count() + 1)

    m1 = DecisionTreeClassifier(labelCol="label", featuresCol="features", maxBins=mb_s, seed=s).fit(tr_t)
    m2 = RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=20, maxBins=mb_s, seed=s).fit(tr_t)
    m3 = LogisticRegression(labelCol="label", featuresCol="features", maxIter=20).fit(tr_t)

    res_24["Decision Tree"].append(acc_eval.evaluate(m1.transform(te_t)))
    res_24["Random Forest"].append(acc_eval.evaluate(m2.transform(te_t)))
    res_24["Logistic Regression"].append(acc_eval.evaluate(m3.transform(te_t)))
    tr_t.unpersist(); te_t.unpersist()

bt24_lines = [
    "=== BT24: Thi nghiem lap lai 5 lan voi 5 seed (42, 7, 2024, 123, 999) ===",
    "Model,Seed42,Seed7,Seed2024,Seed123,Seed999,Mean,Std",
]
with open(os.path.join(CSV_DIR, "bt24_repeated_seeds.csv"), "w", newline="", encoding="utf-8") as cf:
    cw = csv.writer(cf)
    cw.writerow(["Model", "Seed42", "Seed7", "Seed2024", "Seed123", "Seed999", "Mean", "Std"])
    for name, vals in res_24.items():
        mu = statistics.mean(vals)
        sd = statistics.stdev(vals)
        vals_str = ",".join(f"{v:.4f}" for v in vals)
        bt24_lines.append(f"{name},{vals_str},{mu:.4f},{sd:.4f}")
        cw.writerow([name] + [f"{v:.4f}" for v in vals] + [f"{mu:.4f}", f"{sd:.4f}"])

write_txt("bt24_output.txt", "\n".join(bt24_lines))
spark.stop()
