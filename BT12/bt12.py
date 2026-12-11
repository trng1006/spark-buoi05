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
med = train_df.approxQuantile("price", [0.5], 0.001)[0]
tr = train_df.withColumn("label", F.when(F.col("price") >= med, 1.0).otherwise(0.0))
te = test_df.withColumn("label", F.when(F.col("price") >= med, 1.0).otherwise(0.0))
prep = Pipeline(stages=[
    StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep"),
    VectorAssembler(inputCols=["salesRank", "brandIndex"], outputCol="features"),
]).fit(tr)
tr_t, te_t = prep.transform(tr).cache(), prep.transform(te)
mb = max(32, tr.select("brand").distinct().count() + 1)
auc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
acc = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy")
for name, clf in [
    ("DT", DecisionTreeClassifier(labelCol="label", featuresCol="features", maxBins=mb, seed=42)),
    ("RF", RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=20, maxBins=mb, seed=42)),
    ("LR", LogisticRegression(labelCol="label", featuresCol="features", maxIter=30)),
    ("GBT", GBTClassifier(labelCol="label", featuresCol="features", maxIter=15, maxBins=mb, seed=42)),
]:
    p = clf.fit(tr_t).transform(te_t)
    print(name, "AUC=", round(auc.evaluate(p), 4), "Acc=", round(acc.evaluate(p), 4))
spark.stop()
