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

df_m = spark.read.option("header", True).csv("/opt/spark/data/amazon_metadata_missing.csv").select(
    F.col("price").cast("double").alias("price"),
    F.col("salesRank").cast("double").alias("salesRank"),
    "brand", "categories"
).filter(F.col("categories").isNotNull() & F.col("brand").isNotNull())
tr, te = df_m.randomSplit([0.8, 0.2], seed=42)
mb = max(32, tr.select("brand").distinct().count() + 1)
pipe = Pipeline(stages=[
    Imputer(strategy="median", inputCols=["price", "salesRank"], outputCols=["price_imp", "salesRank_imp"]),
    StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["price_imp", "salesRank_imp", "brandIndex"], outputCol="features"),
    RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=20, maxBins=mb, seed=42),
]).fit(tr)
ev = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy")
print("Imputer median Accuracy:", round(ev.evaluate(pipe.transform(te)), 4))
spark.stop()
