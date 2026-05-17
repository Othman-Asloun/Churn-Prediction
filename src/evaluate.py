import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, recall_score, f1_score, confusion_matrix
import mlflow
import mlflow.sklearn
from evidently.report import Report
from evidently.metric_preset import ClassificationPreset, DataDriftPreset
import os
import joblib

model = joblib.load("model.pkl")


df = pd.read_csv("data/churn.csv")


df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna(subset=["TotalCharges"])
df = df.drop(columns=["customerID"])


df["Churn"] = (df["Churn"] == "Yes").astype(int)
cat_cols = df.select_dtypes(include="object").columns
for col in cat_cols:
    df[col] = LabelEncoder().fit_transform(df[col])


X = df.drop(columns=["Churn"])
y = df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Modèle chargé depuis MLflow Registry")

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]


recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average="weighted")
f1_churn = f1_score(y_test, y_pred, average="binary")
cm = confusion_matrix(y_test, y_pred)

print("\n=== Rapport d'évaluation ===")
print(classification_report(y_test, y_pred))
print(f"Matrice de confusion :\n{cm}")
print(f"\nRecall churn   : {recall:.4f}")
print(f"F1 churn       : {f1_churn:.4f}")
print(f"F1 weighted    : {f1:.4f}")

os.makedirs("reports", exist_ok=True)

ref = X_train.copy()
ref["target"] = y_train.values
ref["prediction"] = model.predict(X_train)

cur = X_test.copy()
cur["target"] = y_test.values
cur["prediction"] = y_pred

report = Report(metrics=[
    ClassificationPreset(),
    DataDriftPreset()
])

report.run(reference_data=ref, current_data=cur)
report.save_html("reports/evaluation_report.html")

print("\nRapport Evidently sauvegardé → reports/evaluation_report.html")

with mlflow.start_run(run_name="evaluation"):
    mlflow.log_metric("eval_recall_churn", recall)
    mlflow.log_metric("eval_f1_churn", f1_churn)
    mlflow.log_metric("eval_f1_weighted", f1)
    mlflow.log_artifact("reports/evaluation_report.html")

print("Métriques loggées dans MLflow")