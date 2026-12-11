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

ev = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy")
for s in [42, 7, 2024]:
    tr, te = df.randomSplit([0.8, 0.2], seed=s)
    pr = Pipeline(stages=[
        StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
        StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
        VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
    ]).fit(tr)
    mb = max(32, tr.select("brand").distinct().count() + 1)
    m = RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=20, maxBins=mb, seed=s).fit(pr.transform(tr))
    print(f"seed={s}: acc={ev.evaluate(m.transform(pr.transform(te))):.4f}")
spark.stop()
