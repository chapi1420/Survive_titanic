"""Predict survival for new passengers with the trained model."""

import os
from pathlib import Path

import joblib
import pandas as pd

from titanic.data import FEATURE_COLUMNS, PROJECT_ROOT


def model_path() -> Path:
    """Where the trained model lives. Override with the TITANIC_MODEL_PATH environment variable."""
    return Path(os.environ.get("TITANIC_MODEL_PATH", PROJECT_ROOT / "models" / "model.joblib"))


def load_model(path: Path | None = None):
    path = path or model_path()
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run `python -m titanic.train` first.")
    return joblib.load(path)


def to_frame(passengers: list[dict]) -> pd.DataFrame:
    """Build a DataFrame with every raw column the pipeline expects. Missing fields become NaN."""
    df = pd.DataFrame(passengers)
    for column in FEATURE_COLUMNS:
        if column not in df:
            df[column] = None
    df["name"] = df["name"].fillna("Unknown, Mr. Unknown")  # no title -> treated like 'Mr'
    df["ticket"] = df["ticket"].fillna("UNKNOWN")
    for column in ["age", "fare"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df[FEATURE_COLUMNS]


def predict_survival(passengers: list[dict], model=None) -> list[float]:
    """Probability of survival (0 to 1) for each passenger."""
    model = model if model is not None else load_model()
    return model.predict_proba(to_frame(passengers))[:, 1].tolist()
