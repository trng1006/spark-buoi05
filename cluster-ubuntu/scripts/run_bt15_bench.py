#!/usr/bin/env python3
"""BT15: So sanh thoi gian chay Random Forest (numTrees=50, seed=42, train.cache()) giua local[*] va cluster (3 lan moi che do)."""
import csv
import os
import statistics
import sys
import time
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

RES = sys.argv[1]
CSV_DIR = os.path.join(RES, "csv")
os.makedirs(CSV_DIR, exist_ok=True)
DATA_CSV = "file:///opt/spark/data/amazon_metadata.csv"


def run_once(master_url, trial):
    t_total0 = time.perf_counter()
    builder = (
        SparkSession.builder
        .appName(f"BT15_{master_url.replace(':', '_').replace('/', '_')}_t{trial}")
        .master(master_url)
        .config("spark.driver.memory", "3g")
    )
    if master_url.startswith("spark://"):
        builder = (
            builder
            .config("spark.executor.memory", "2g")
            .config("spark.executor.cores", "2")
        )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    df = spark.read.option("header", True).option("inferSchema", True).csv(DATA_CSV)
    df = df.select("price", "salesRank", "brand", "categories").na.drop()
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    prep = Pipeline(stages=[
        StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
        StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
        VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
    ]).fit(train_df)
    train = prep.transform(train_df).select("features", "label").cache()
    test = prep.transform(test_df).select("features", "label")
    _ = train.count()  # materialize cache truoc khi do thoi gian huan luyen
    max_bins = max(32, train_df.select("brand").distinct().count() + 1)

    t_fit0 = time.perf_counter()
    model = RandomForestClassifier(
        labelCol="label", featuresCol="features", numTrees=50, maxBins=max_bins, seed=42
    ).fit(train)
    fit_sec = time.perf_counter() - t_fit0

    acc = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy").evaluate(model.transform(test))
    spark.stop()
    total_sec = time.perf_counter() - t_total0
    return fit_sec, total_sec, acc


rows = []
for mode_name, master_url in [("local[*]", "local[*]"), ("cluster (spark://spark-master:7077)", "spark://spark-master:7077")]:
    for trial in [1, 2, 3]:
        fit_s, tot_s, acc = run_once(master_url, trial)
        print(f"[BT15] {mode_name} trial {trial}: fit={fit_s:.2f}s, total={tot_s:.2f}s, acc={acc:.4f}")
        rows.append((mode_name, trial, fit_s, tot_s, acc))

with open(os.path.join(CSV_DIR, "bt15_local_vs_cluster.csv"), "w", newline="", encoding="utf-8") as cf:
    cw = csv.writer(cf)
    cw.writerow(["Mode", "Trial", "FitSec", "TotalSec", "Accuracy"])
    for r in rows:
        cw.writerow([r[0], r[1], f"{r[2]:.2f}", f"{r[3]:.2f}", f"{r[4]:.4f}"])

lines = ["=== BT15: So sanh thoi gian chay Random Forest (numTrees=50, seed=42, train.cache()) ===", "Mode,Trial,FitSec,TotalSec,Accuracy"]
for r in rows:
    lines.append(f"{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]:.4f}")

lines.append("\n=== Tong hop trung binh 3 lan chay ===")
lines.append("Mode,AvgFitSec,StdFitSec,AvgTotalSec,StdTotalSec")
for mode_name in ["local[*]", "cluster (spark://spark-master:7077)"]:
    fits = [r[2] for r in rows if r[0] == mode_name]
    tots = [r[3] for r in rows if r[0] == mode_name]
    lines.append(
        f"{mode_name},{statistics.mean(fits):.2f},{statistics.stdev(fits):.2f},"
        f"{statistics.mean(tots):.2f},{statistics.stdev(tots):.2f}"
    )

with open(os.path.join(RES, "bt15_output.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("[DONE] bt15_output.txt")
