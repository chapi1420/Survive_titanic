"""REST API for survival predictions.

Run with:  uvicorn titanic.api:app --reload
Docs at:   http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager
from typing import Literal

import joblib
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from titanic.predict import load_model, model_path, predict_survival


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup. If none is saved yet, train one (takes a few seconds)."""
    path = model_path()
    if not path.exists():
        from titanic.train import build_model

        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(build_model(), path)
    app.state.model = load_model(path)
    yield


app = FastAPI(
    title="Titanic Survival API",
    description="Would this passenger have survived the Titanic? Returns a survival probability.",
    version="1.0.0",
    lifespan=lifespan,
)


class Passenger(BaseModel):
    pclass: Literal[1, 2, 3] = Field(description="Ticket class")
    sex: Literal["female", "male"]
    age: float | None = Field(default=None, ge=0, le=100, description="Age in years")
    sibsp: int = Field(default=0, ge=0, le=10, description="Siblings and spouses aboard")
    parch: int = Field(default=0, ge=0, le=10, description="Parents and children aboard")
    fare: float | None = Field(default=None, ge=0, description="Ticket price in pounds")
    embarked: Literal["C", "Q", "S"] | None = Field(default=None, description="Port of embarkation")
    name: str | None = Field(default=None, description="Full name, e.g. 'Dawson, Mr. Jack'. Used for the title.")
    cabin: str | None = Field(default=None, description="Cabin, e.g. 'B96'")
    ticket: str | None = None

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"pclass": 1, "sex": "female", "age": 17, "sibsp": 0, "parch": 1, "fare": 100.0,
                 "embarked": "S", "name": "DeWitt Bukater, Miss. Rose", "cabin": "B52"}
            ]
        }
    }


class Prediction(BaseModel):
    survival_probability: float
    survived: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(passenger: Passenger, request: Request) -> Prediction:
    probability = predict_survival([passenger.model_dump()], model=request.app.state.model)[0]
    return Prediction(survival_probability=round(probability, 4), survived=probability >= 0.5)


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(passengers: list[Passenger], request: Request) -> list[Prediction]:
    probabilities = predict_survival([p.model_dump() for p in passengers], model=request.app.state.model)
    return [Prediction(survival_probability=round(p, 4), survived=p >= 0.5) for p in probabilities]
