import sqlite3
import time
from typing import Dict

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Defect Prediction API")

bundle = joblib.load("results/defect_model.pkl")
model = bundle["model"]
feature_columns = bundle["feature_columns"]
model_name = bundle["model_name"]

DB_PATH = "results/predictions.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT,
            model_name TEXT,
            payload TEXT,
            prediction INTEGER,
            probability REAL
        )
        """
    )
    conn.commit()
    conn.close()


init_db()


class Sample(BaseModel):
    ProductionVolume: float
    ProductionCost: float
    SupplierQuality: float
    DeliveryDelay: float
    DefectRate: float
    QualityScore: float
    MaintenanceHours: float
    DowntimePercentage: float
    InventoryTurnover: float
    StockoutRate: float
    WorkerProductivity: float
    SafetyIncidents: float
    EnergyConsumption: float
    EnergyEfficiency: float
    AdditiveProcessTime: float
    AdditiveMaterialCost: float


@app.get("/health")
def health():
    return {"status": "ok", "model": model_name}


@app.post("/predict")
def predict(sample: Sample) -> Dict:
    data = sample.model_dump()
    X = pd.DataFrame([data])[feature_columns]

    pred = int(model.predict(X)[0])
    prob = float(model.predict_proba(X)[0][1])

    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO predictions(ts, model_name, payload, prediction, probability) VALUES (?, ?, ?, ?, ?)",
        (time.strftime("%Y-%m-%d %H:%M:%S"), model_name, str(data), pred, prob),
    )
    conn.commit()
    conn.close()

    return {
        "prediction": pred,
        "label": "高缺陷风险" if pred == 1 else "低缺陷风险",
        "probability": round(prob, 4),
        "model": model_name,
    }


@app.get("/history")
def history(limit: int = 20):
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT ts, model_name, prediction, probability FROM predictions ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    conn.close()
    return [
        {"ts": r[0], "model_name": r[1], "prediction": r[2], "probability": r[3]}
        for r in rows
    ]