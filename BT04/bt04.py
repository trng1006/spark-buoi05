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

top5 = [r["categories"] for r in df.groupBy("categories").count().orderBy(F.col("count").desc()).limit(5).collect()]
df5 = df.filter(F.col("categories").isin(top5))
tr5, te5 = df5.randomSplit([0.8, 0.2], seed=42)
prep5 = Pipeline(stages=[
    StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
]).fit(tr5)
mb5 = max(32, tr5.select("brand").distinct().count() + 1)
m5 = DecisionTreeClassifier(labelCol="label", featuresCol="features", maxBins=mb5, seed=42).fit(prep5.transform(tr5))
ev = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy")
print("Top 5 classes DT Accuracy:", round(ev.evaluate(m5.transform(prep5.transform(te5))), 4))
spark.stop()
