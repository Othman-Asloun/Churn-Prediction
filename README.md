# Churn Prediction : ML Engineer Project

> End-to-end machine learning pipeline for customer churn prediction, from training to production deployment.

![Python](https://img.shields.io/badge/Python-3.12-blue?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?style=flat-square&logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57-FF4B4B?style=flat-square&logo=streamlit)
![MLflow](https://img.shields.io/badge/MLflow-3.12-0194E2?style=flat-square&logo=mlflow)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker)

---

## Overview

This project implements a full MLOps pipeline to predict customer churn for a telecom company. It covers data preprocessing, model training with experiment tracking, REST API deployment, and an interactive dashboard — all containerized with Docker.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Docker Compose                        │
│                                                          │
│   ┌──────────────────┐       ┌──────────────────────┐   │
│   │   Streamlit UI   │──────▶│    FastAPI (REST)    │   │
│   │   :8501          │       │    :8000             │   │
│   └──────────────────┘       └──────────┬───────────┘   │
│                                         │                │
│                              ┌──────────▼───────────┐   │
│                              │    model.pkl         │   │
│                              │  (joblib / sklearn)  │   │
│                              └──────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

---

## Stack

| Layer | Technology |
|---|---|
| Data processing | Pandas, Scikit-learn |
| Models | Logistic Regression, Random Forest, XGBoost |
| Experiment tracking | MLflow |
| Monitoring | Evidently AI |
| API | FastAPI + Uvicorn |
| UI | Streamlit + Plotly |
| Containerization | Docker + Docker Compose |

---

## ML Pipeline

### 1. Training (`src/train.py`)
- Preprocessing: encoding, scaling, class balancing
- 3 models compared: Logistic Regression, Random Forest, XGBoost
- 5-fold cross-validation with recall optimization
- Automatic experiment tracking and model registry via MLflow

### 2. Evaluation (`src/evaluate.py`)
- Metrics: Recall, F1-score, Confusion Matrix
- Data drift and classification report via Evidently AI
- HTML report exported to `reports/`

### 3. API (`src/predict.py`)
- REST endpoint `POST /predict` returning churn probability
- Input validation via Pydantic
- Health check endpoint `GET /health`

### 4. Dashboard (`src/app.py`)
- Interactive customer profile form
- Real-time prediction with probability gauge
- Automatic risk signal detection

---

## Getting Started

### Prerequisites
- Docker & Docker Compose
- Python 3.12 (for local development)

### Run with Docker

```bash
# Clone the repo
git clone https://github.com/Othman-Asloun/Churn-Prediction.git
cd Churn-Prediction

# Train the model first (requires local Python env)
pip install -r requirements-api.txt
python src/train.py

# Launch all services
docker-compose up --build
```

- **Streamlit UI** → http://localhost:8501
- **API docs (Swagger)** → http://localhost:8001/docs

### Run locally (without Docker)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Train
python src/train.py

# Evaluate
python src/evaluate.py

# API
uvicorn src.predict:app --reload

# UI (new terminal)
streamlit run src/app.py
```

---

## API Usage

```bash
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": 1,
    "SeniorCitizen": 0,
    "Partner": 1,
    "Dependents": 0,
    "tenure": 12,
    "PhoneService": 1,
    "MultipleLines": 0,
    "InternetService": 1,
    "OnlineSecurity": 0,
    "OnlineBackup": 1,
    "DeviceProtection": 0,
    "TechSupport": 0,
    "StreamingTV": 1,
    "StreamingMovies": 0,
    "Contract": 0,
    "PaperlessBilling": 1,
    "PaymentMethod": 2,
    "MonthlyCharges": 65.5,
    "TotalCharges": 786.0
  }'
```

**Response:**
```json
{
  "churn": true,
  "churn_probability": 0.7317
}
```

---

## Project Structure

```
Churn-Prediction/
├── src/
│   ├── train.py          # Model training & MLflow tracking
│   ├── evaluate.py       # Evaluation & Evidently report
│   ├── predict.py        # FastAPI REST API
│   └── app.py            # Streamlit dashboard
├── data/                 # Dataset (not versioned)
├── reports/              # Evidently HTML reports
├── Dockerfile.api
├── Dockerfile.streamlit
├── docker-compose.yml
├── requirements-api.txt
└── requirements-streamlit.txt
```

---

## Results

| Model | CV Recall | Test Recall | F1 (churn) |
|---|---|---|---|
| Logistic Regression | ~0.77 | ~0.79 | ~0.63 |
| Random Forest | ~0.74 | ~0.76 | ~0.65 |
| XGBoost | ~0.76 | ~0.78 | ~0.66 |

> Best model selected automatically based on recall (churn class priority).

---

## Author

**Othman Asloun** — ML Engineer  
[LinkedIn](https://www.linkedin.com/in/othman-asloun) · [GitHub](https://github.com/Othman-Asloun)