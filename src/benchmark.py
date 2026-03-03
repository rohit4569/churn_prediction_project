import time
import pandas as pd
from pyspark.sql import SparkSession

CSV_PATH = "data/raw/telco_churn.csv"

def spark_benchmark():
    spark = SparkSession.builder.appName("SparkBenchmark").getOrCreate()
    t0 = time.time()
    df = spark.read.option("header", True).option("inferSchema", True).csv(CSV_PATH)
    df.count()
    t1 = time.time()
    spark.stop()
    return t1 - t0

def pandas_benchmark():
    t0 = time.time()
    df = pd.read_csv(CSV_PATH)
    len(df)
    t1 = time.time()
    return t1 - t0

if __name__ == "__main__":
    p = pandas_benchmark()
    s = spark_benchmark()
    print(f"Pandas load+count time: {p:.4f} sec")
    print(f"Spark  load+count time: {s:.4f} sec")