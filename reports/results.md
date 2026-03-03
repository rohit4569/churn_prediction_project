# Results Summary

## Dataset
- Source: Telco Customer Churn
- Original rows: 7,043
- Scaled rows: 1,200,000 (Spark union + limit)

## SparkSQL Insights
- Contract churn counts: (copy from run_log.txt)
- InternetService churn rates: (copy from run_log.txt)

## Modeling
Models:
- Logistic Regression
- Random Forest
- Gradient Boosted Trees

Best Model: <fill from run_log.txt>
Best AUC: <fill from run_log.txt>
Best F1: <fill from run_log.txt>

## Outputs
- Predictions: outputs/predictions_parquet/
- High-risk list: outputs/high_risk_customers_csv/
- Saved model: models/best_model/
Best Model:LogisticRegression with AUC 0.8368

Best Model: LogisticRegression
Best AUC:0.8368
Best F1:(copy the LR F1 from run_log.txt)
