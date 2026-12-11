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
    StringIndexer(inputCol="categories", outputCol="label", handleInvalid="skip"),
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["price", "salesRank", "brandIndex"], outputCol="features"),
]).fit(train_df)
train = prep.transform(train_df).cache()
test = prep.transform(test_df)
max_bins = max(32, train_df.select("brand").distinct().count() + 1)
evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")

for d in [3, 5, 10]:
    m = DecisionTreeClassifier(labelCol="label", featuresCol="features", maxDepth=d, maxBins=max_bins, seed=42).fit(train)
    print(f"maxDepth={d}: Train={evaluator.evaluate(m.transform(train)):.4f}, Test={evaluator.evaluate(m.transform(test)):.4f}")
spark.stop()
