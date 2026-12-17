import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
model = joblib.load("model.joblib")   # loaded once, when the server starts

FEATURES = ["air_temp_k", "process_temp_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"]


class Machine(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(machine: Machine):
    X = pd.DataFrame([machine.model_dump()], columns=FEATURES)
    prediction = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0, 1])
    return {"prediction": prediction, "failure_probability": probability}