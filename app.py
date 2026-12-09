from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()
model = joblib.load("model.pkl")

class Flower(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/")
def home():
    return {"message": "ML API is running"}

@app.post("/predict")
def predict(data: Flower):
    X = [[data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]]
    return {"prediction": str(model.predict(X)[0])}
