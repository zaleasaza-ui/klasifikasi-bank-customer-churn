from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(
    title="Klasifikasi Bank Customer Churn",
    description="API untuk klasifikasi kemungkinan nasabah keluar dari bank"
)

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
model = joblib.load(MODEL_PATH)


class DataNasabah(BaseModel):
    CreditScore: int = Field(ge=350, le=850)
    Geography: Literal["France", "Germany", "Spain"]
    Gender: Literal["Female", "Male"]
    Age: int = Field(ge=18, le=92)
    Tenure: int = Field(ge=0, le=10)
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(ge=1, le=4)
    HasCrCard: int = Field(ge=0, le=1)
    IsActiveMember: int = Field(ge=0, le=1)
    EstimatedSalary: float = Field(ge=0, le=200000)


@app.get("/")
def home():
    return {"pesan": "API Bank Customer Churn berjalan"}


@app.get("/health")
def health():
    return {"status": "API berjalan"}


@app.post("/predict")
def predict(data: DataNasabah):
    df = pd.DataFrame([data.model_dump()])
    hasil = int(model.predict(df)[0])
    probabilitas = float(model.predict_proba(df)[0][1])

    return {
        "hasil_klasifikasi": (
            "Churn (Nasabah Berpotensi Keluar)"
            if hasil == 1
            else "Tidak Churn (Nasabah Berpotensi Tetap)"
        ),
        "kode": hasil,
        "probabilitas_churn": round(probabilitas, 4)
    }
