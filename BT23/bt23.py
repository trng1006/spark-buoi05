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

train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
prep = Pipeline(stages=[
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["salesRank", "brandIndex"], outputCol="features"),
]).fit(train_df)
tr = prep.transform(train_df).select(F.col("price").cast("double").alias("label"), "features")
te = prep.transform(test_df).select(F.col("price").cast("double").alias("label"), "features")
mb = max(32, train_df.select("brand").distinct().count() + 1)
mean_p = tr.agg(F.avg("label")).collect()[0][0]
preds = [
    ("Baseline", te.withColumn("prediction", F.lit(float(mean_p)))),
    ("LinearRegression", LinearRegression(labelCol="label", featuresCol="features").fit(tr).transform(te)),
    ("RandomForestRegressor", RandomForestRegressor(labelCol="label", featuresCol="features", numTrees=20, maxBins=mb, seed=42).fit(tr).transform(te)),
]
for name, p in preds:
    vals = {m: round(RegressionEvaluator(labelCol="label", metricName=m).evaluate(p), 4) for m in ["rmse", "mae", "r2"]}
    print(name, vals)
spark.stop()
