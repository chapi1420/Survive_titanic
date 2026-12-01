"""Loading the Titanic data and splitting it for training and evaluation."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "titanic3.csv"

TARGET = "survived"

# Recorded after the sinking, so they reveal the answer (see data/README.md)
LEAKY_COLUMNS = ["boat", "body"]
# Free text the model doesn't use
UNUSED_COLUMNS = ["home.dest"]

FEATURE_COLUMNS = ["pclass", "name", "sex", "age", "sibsp", "parch", "ticket", "fare", "cabin", "embarked"]

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_raw(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw passenger list."""
    return pd.read_csv(path)


def load_dataset(path: Path = RAW_DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Return the features X (without leaky or unused columns) and the target y."""
    df = load_raw(path)
    df = df.drop(columns=LEAKY_COLUMNS + UNUSED_COLUMNS)
    return df[FEATURE_COLUMNS], df[TARGET].astype(int)


def split(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Hold out 20% of passengers for the final test. Stratified so both sets have the same survival rate."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
