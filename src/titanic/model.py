"""Model pipelines: feature engineering, preprocessing and a classifier in one object."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from titanic.data import RANDOM_STATE
from titanic.features import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TitanicFeatures

CV_SCORING = ["accuracy", "roc_auc", "f1"]


class GenderBaseline(ClassifierMixin, BaseEstimator):
    """'Women survive, men don't.' Any real model has to beat this."""

    def fit(self, X: pd.DataFrame, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = (X["sex"] == "female").astype(float).to_numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_preprocessor() -> ColumnTransformer:
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
            ("binary", "passthrough", BINARY_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def build_pipeline(classifier) -> Pipeline:
    return Pipeline(
        [
            ("features", TitanicFeatures()),
            ("preprocess", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def candidate_models() -> dict[str, object]:
    """Every model compared during training."""
    return {
        "Gender baseline": GenderBaseline(),
        "Logistic Regression": build_pipeline(LogisticRegression(C=0.5, solver="liblinear")),
        "Random Forest": build_pipeline(
            RandomForestClassifier(n_estimators=400, max_depth=7, min_samples_leaf=2, random_state=RANDOM_STATE)
        ),
        "Gradient Boosting": build_pipeline(
            HistGradientBoostingClassifier(
                learning_rate=0.05, max_depth=3, max_iter=200, l2_regularization=1.0, random_state=RANDOM_STATE
            )
        ),
    }


def cross_validate_models(models: dict[str, object], X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """5-fold stratified cross-validation on the training set. Returns mean and std per metric."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv, scoring=CV_SCORING)
        row = {"model": name}
        for metric in CV_SCORING:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std()
        rows.append(row)
    return pd.DataFrame(rows).set_index("model").sort_values("roc_auc_mean", ascending=False)
