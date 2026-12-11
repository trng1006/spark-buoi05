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
    OneHotEncoder(inputCols=["brandIndex"], outputCols=["brandVec"]),
    VectorAssembler(inputCols=["price", "salesRank"], outputCol="numRaw"),
    StandardScaler(inputCol="numRaw", outputCol="numZ", withMean=True, withStd=True),
    VectorAssembler(inputCols=["numZ", "brandVec"], outputCol="features"),
]).fit(train_df)
tr, te = prep.transform(train_df).select("features", "label"), prep.transform(test_df).select("features", "label")
N = tr.count()
cnts = tr.groupBy("label").count().collect()
K = len(cnts)
w_df = spark.createDataFrame([(float(r["label"]), float(N)/(K*float(r["count"]))) for r in cnts], ["label", "w"])
tr_w = tr.join(w_df, on="label", how="left")
for name, m in [
    ("Unweighted", LogisticRegression(labelCol="label", featuresCol="features", maxIter=50).fit(tr)),
    ("Weighted", LogisticRegression(labelCol="label", featuresCol="features", weightCol="w", maxIter=50).fit(tr_w)),
]:
    p = m.transform(te)
    print(name, "F1=", round(MulticlassClassificationEvaluator(labelCol="label", metricName="f1").evaluate(p), 4),
          "wRecall=", round(MulticlassClassificationEvaluator(labelCol="label", metricName="weightedRecall").evaluate(p), 4))
spark.stop()
