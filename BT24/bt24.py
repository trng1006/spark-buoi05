from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler, OneHotEncoder, Imputer
from pyspark.ml.classification import DecisionTreeClassifier, RandomForestClassifier, LogisticRegression, GBTClassifier
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator, RegressionEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
import time

spark = SparkSession.builder.appName("Buoi05_Lab").master("local[*]").getOrCreate()
df_raw = spark.read.option("header", True).option("inferSchema", True).csv("/opt/spark/data/amazon_metadata.csv")
df = df_raw.select("price", "salesRank", "brand", "categories").na.drop()

import statistics
ev = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy")
res = {"DT": [], "RF": [], "LR": []}
for s in [42, 7, 2024, 123, 999]:
    tr, te = df.randomSplit([0.8, 0.2], seed=s)
    pr = Pipeline(stages=[
        StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
        StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
        VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
    ]).fit(tr)
    tr_t, te_t = pr.transform(tr).cache(), pr.transform(te)
    mb = max(32, tr.select("brand").distinct().count() + 1)
    res["DT"].append(ev.evaluate(DecisionTreeClassifier(labelCol="label", featuresCol="features", maxBins=mb, seed=s).fit(tr_t).transform(te_t)))
    res["RF"].append(ev.evaluate(RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=20, maxBins=mb, seed=s).fit(tr_t).transform(te_t)))
    res["LR"].append(ev.evaluate(LogisticRegression(labelCol="label", featuresCol="features", maxIter=20).fit(tr_t).transform(te_t)))
for k, v in res.items():
    print(f"{k}: mean={statistics.mean(v):.4f} +/- std={statistics.stdev(v):.4f}")
spark.stop()
