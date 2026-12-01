"""Feature engineering for the Titanic passenger list.

Everything that is learned from data (median ages, ticket group sizes) is learned in `fit`,
so it only ever sees the training passengers. That keeps information from the test set
from leaking into the features.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TITLE_MAP = {
    "Mr": "Mr",
    "Mrs": "Mrs",
    "Mme": "Mrs",
    "Miss": "Miss",
    "Mlle": "Miss",
    "Ms": "Miss",
    "Master": "Master",
}
RARE_TITLE = "Rare"  # Dr, Rev, Col, Major, Capt, Sir, Lady, the Countess, ...

NUMERIC_FEATURES = ["age", "fare_per_person", "family_size", "ticket_group_size"]
CATEGORICAL_FEATURES = ["pclass", "sex", "title", "deck", "embarked"]
BINARY_FEATURES = ["is_alone", "has_cabin", "is_child"]
OUTPUT_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES


def extract_title(name: pd.Series) -> pd.Series:
    """'Allen, Miss. Elisabeth Walton' -> 'Miss'. Uncommon titles become 'Rare'."""
    raw = name.str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
    return raw.map(TITLE_MAP).fillna(RARE_TITLE)


def extract_deck(cabin: pd.Series) -> pd.Series:
    """'C85' -> 'C'. Passengers without a cabin get 'U' (unknown)."""
    return cabin.fillna("U").astype(str).str[0].replace({"T": "U"})  # 'T' is a single passenger


class TitanicFeatures(TransformerMixin, BaseEstimator):
    """Turn raw passenger columns into model features."""

    def fit(self, X: pd.DataFrame, y=None):
        titles = extract_title(X["name"])
        self.overall_median_age_ = float(X["age"].median())
        self.median_age_by_title_ = X["age"].groupby(titles).median().to_dict()
        self.ticket_counts_ = X["ticket"].value_counts().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        out = pd.DataFrame(index=X.index)

        out["title"] = extract_title(X["name"])

        # Age is missing for 20% of passengers. The median age per title is a much better
        # guess than one overall median: a 'Master' is a boy, a 'Mrs' a married woman.
        title_median = out["title"].map(self.median_age_by_title_).astype(float)
        out["age"] = X["age"].fillna(title_median).fillna(self.overall_median_age_)
        out["is_child"] = (out["age"] < 13).astype(int)

        out["family_size"] = X["sibsp"] + X["parch"] + 1
        out["is_alone"] = (out["family_size"] == 1).astype(int)

        # People travelling together shared one ticket, and the fare is for the whole ticket
        group = X["ticket"].map(self.ticket_counts_).fillna(1).astype(int)
        out["ticket_group_size"] = np.maximum(group, 1)
        out["fare_per_person"] = X["fare"] / out["ticket_group_size"]

        out["deck"] = extract_deck(X["cabin"])
        out["has_cabin"] = X["cabin"].notna().astype(int)

        out["pclass"] = X["pclass"].astype(str)
        out["sex"] = X["sex"]
        out["embarked"] = X["embarked"]

        return out[OUTPUT_COLUMNS]

    def get_feature_names_out(self, input_features=None):
        return np.array(OUTPUT_COLUMNS, dtype=object)
