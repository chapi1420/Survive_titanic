"""Metrics and charts for the held-out test set."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from titanic.data import RANDOM_STATE


def holdout_metrics(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
    }


def plot_confusion_matrix(model, X_test, y_test, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, display_labels=["Died", "Survived"], cmap="Blues", colorbar=False, ax=ax
    )
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_roc_curves(models: dict[str, object], X_test, y_test, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set_title("ROC curves (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def feature_importance(model, X_test, y_test) -> pd.Series:
    """Permutation importance: how much ROC-AUC drops when one raw column is shuffled."""
    result = permutation_importance(
        model, X_test, y_test, scoring="roc_auc", n_repeats=20, random_state=RANDOM_STATE
    )
    return pd.Series(result.importances_mean, index=X_test.columns).sort_values()


# What the model actually uses from each raw column
COLUMN_LABELS = {
    "name": "name (title)",
    "cabin": "cabin (deck)",
    "ticket": "ticket (group size)",
    "sibsp": "sibsp (family size)",
    "parch": "parch (family size)",
    "fare": "fare (per person)",
}


def plot_feature_importance(importance: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    importance.rename(index=COLUMN_LABELS).plot.barh(ax=ax, color="#2b6cb0")
    ax.set_xlabel("Drop in ROC-AUC when the column is shuffled")
    ax.set_title("What the model relies on")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
