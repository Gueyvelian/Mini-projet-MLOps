import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = os.getenv("MODEL_PATH", "/app/model.joblib")
VERSION = os.getenv("MODEL_VERSION", "v1")
model = joblib.load(MODEL_PATH)
app = FastAPI(title="Breast Cancer API")


class Request(BaseModel):
    features: list[float]


@app.get("/health")
def health():
    return {"status": "ok", "model_version": VERSION}


@app.post("/predict")
def predict(req: Request):
    cols = list(model.feature_names_in_)
    if len(req.features) != len(cols):
        raise HTTPException(400, f"{len(cols)} features attendues")
    pred = int(model.predict(pd.DataFrame([req.features], columns=cols))[0])
    return {"prediction": pred, "model_version": VERSION}