from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.functions import vector_to_array

RAW_PATH = "data/raw/telco_churn.csv"
TARGET_ROWS = 1_200_000

PRED_OUT = "outputs/predictions_parquet"
HIGH_RISK_OUT = "outputs/high_risk_customers_csv"
MODEL_OUT = "models/best_model"


def create_spark():
    return SparkSession.builder.appName("ChurnPrediction").getOrCreate()


def load_csv(spark, path):
    return (spark.read
            .option("header", True)
            .option("inferSchema", True)
            .csv(path))


def scale_to_big(df, target_rows):
    current = df.count()
    if current >= target_rows:
        return df.limit(target_rows)

    multiplier = (target_rows // current) + 1
    big = df
    for _ in range(multiplier - 1):
        big = big.unionByName(df)
    return big.limit(target_rows)

def clean_and_label(df):
    df = df.dropDuplicates()

    if "Churn" not in df.columns:
        raise ValueError("Expected 'Churn' column with Yes/No values.")

    df = df.withColumn(
        "label",
        F.when(F.col("Churn") == "Yes", 1).otherwise(0)
    )

    # Safe TotalCharges handling (Spark 4 compatible)
    if "TotalCharges" in df.columns:
        df = df.withColumn(
            "TotalCharges",
            F.expr("""
                CASE
                    WHEN trim(TotalCharges) = '' THEN NULL
                    ELSE CAST(TotalCharges AS DOUBLE)
                END
            """)
        )

        df = df.fillna({"TotalCharges": 0.0})

    df = df.fillna("unknown")

    return df


def run_sql_analytics(df):
    df.createOrReplaceTempView("customers")

    print("\nChurn count by Contract:")
    df.sparkSession.sql("""
        SELECT Contract, COUNT(*) AS churn_count
        FROM customers
        WHERE label = 1
        GROUP BY Contract
        ORDER BY churn_count DESC
    """).show(truncate=False)

    print("\nChurn rate by InternetService:")
    df.sparkSession.sql("""
        SELECT InternetService, AVG(label) AS churn_rate
        FROM customers
        GROUP BY InternetService
        ORDER BY churn_rate DESC
    """).show(truncate=False)


def build_features_and_train(df):
    categorical_cols = ["gender", "Contract", "PaymentMethod", "InternetService"]
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

    categorical_cols = [c for c in categorical_cols if c in df.columns]
    numeric_cols = [c for c in numeric_cols if c in df.columns]

    indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
                for c in categorical_cols]
    encoders = [OneHotEncoder(inputCol=f"{c}_idx", outputCol=f"{c}_ohe")
                for c in categorical_cols]

    assembler_inputs = [f"{c}_ohe" for c in categorical_cols] + numeric_cols
    assembler = VectorAssembler(inputCols=assembler_inputs, outputCol="features")

    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

    models = {
        "LogisticRegression": LogisticRegression(featuresCol="features", labelCol="label"),
        "RandomForest": RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=150),
        "GBT": GBTClassifier(featuresCol="features", labelCol="label", maxIter=60),
    }

    auc_eval = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    f1_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")

    best = {"name": None, "auc": -1, "model": None, "preds": None}

    for name, clf in models.items():
        pipeline = Pipeline(stages=indexers + encoders + [assembler, clf])
        model = pipeline.fit(train_df)
        preds = model.transform(test_df)

        auc = auc_eval.evaluate(preds)
        f1 = f1_eval.evaluate(preds)

        print(f"\n{name} -> AUC: {auc:.4f}, F1: {f1:.4f}")
        preds.groupBy("label", "prediction").count().orderBy("label", "prediction").show()

        if auc > best["auc"]:
            best = {"name": name, "auc": auc, "model": model, "preds": preds}

    return best


def save_outputs(best):
    preds = best["preds"].withColumn("churn_probability", F.col("probability")[1])
    preds.write.mode("overwrite").parquet(PRED_OUT)

    if "customerID" in preds.columns:
        high_risk = preds.select("customerID", "churn_probability").orderBy(F.desc("churn_probability"))
    else:
        high_risk = preds.select("churn_probability").orderBy(F.desc("churn_probability"))

    (high_risk.coalesce(1)
             .write.mode("overwrite")
             .option("header", True)
             .csv(HIGH_RISK_OUT))

    best["model"].write().overwrite().save(MODEL_OUT)

    print("\nSaved outputs:")
    print("Predictions:", PRED_OUT)
    print("High-risk CSV:", HIGH_RISK_OUT)
    print("Model:", MODEL_OUT)


def main():
    spark = create_spark()

    df = load_csv(spark, RAW_PATH)
    print("Raw rows:", df.count())

    df = scale_to_big(df, TARGET_ROWS)
    print("Scaled rows:", df.count())

    df = clean_and_label(df)

    run_sql_analytics(df)

    best = build_features_and_train(df)
    print(f"\nBEST MODEL: {best['name']} with AUC {best['auc']:.4f}")

    save_outputs(best)

    spark.stop()


if __name__ == "__main__":
    main()