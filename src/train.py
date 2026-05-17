import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, classification_report, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import mlflow
import mlflow.sklearn
import os
import joblib


# 1. MLflow — SQLite
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("churn-prediction")

# 2. Chargement
df = pd.read_csv("data/churn.csv")

# 3. Nettoyage
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna(subset=["TotalCharges"])
df = df.drop(columns=["customerID"])

# 4. Encoding
df["Churn"] = (df["Churn"] == "Yes").astype(int)
cat_cols = df.select_dtypes(include="object").columns
for col in cat_cols:
    df[col] = LabelEncoder().fit_transform(df[col])

# 5. Split
X = df.drop(columns=["Churn"])
y = df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Modèles — class_weight balanced + pipeline pour LR
models = {
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ]),
    "RandomForest": RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight="balanced"
    ),
    "XGBoost": XGBClassifier(
        n_estimators=100, random_state=42, eval_metric="logloss",
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum()
    )
}

best_recall = 0
best_model_name = ""
best_run_id = ""

for name, model in models.items():
    with mlflow.start_run(run_name=name) as run:

        cv_scores = cross_val_score(
            model, X_train, y_train, cv=5, scoring="recall"
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        f1 = f1_score(y_test, y_pred, average="weighted")
        f1_churn = f1_score(y_test, y_pred, average="binary")
        recall = recall_score(y_test, y_pred)

        mlflow.log_param("model", name)
        mlflow.log_metric("cv_recall_mean", cv_scores.mean())
        mlflow.log_metric("cv_recall_std", cv_scores.std())
        mlflow.log_metric("test_f1_weighted", f1)
        mlflow.log_metric("test_f1_churn", f1_churn)
        mlflow.log_metric("test_recall_churn", recall)
        mlflow.sklearn.log_model(model, "model")

        print(f"\n{name}")
        print(f"CV Recall : {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        print(classification_report(y_test, y_pred))

        if recall > best_recall:
            best_recall = recall
            best_model_name = name
            best_run_id = run.info.run_id

best_model_uri = f"runs:/{best_run_id}/model"
best_model = mlflow.sklearn.load_model(best_model_uri)
joblib.dump(best_model, "model.pkl")

print("Modèle sauvegardé → model.pkl")
print(f"\nMeilleur modèle : {best_model_name} — Recall : {best_recall:.4f}")
print(f"Modèle enregistré dans MLflow Registry → churn-best-model")