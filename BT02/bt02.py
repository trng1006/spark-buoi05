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

df.select("price", "salesRank").describe().show()
df.select("price", "salesRank").summary().show()
spark.stop()
