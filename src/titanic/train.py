"""Train and compare the models, evaluate the best one on the held-out test set, and save it.

Run with:  python -m titanic.train
"""

import json
from pathlib import Path

import joblib

from titanic.data import PROJECT_ROOT, load_dataset, split
from titanic.evaluate import (
    feature_importance,
    holdout_metrics,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_curves,
)
from titanic.model import candidate_models, cross_validate_models

MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def train_best_model(X_train, y_train):
    """Cross-validate every candidate, then refit the one with the best ROC-AUC on all training data."""
    models = candidate_models()
    cv_results = cross_validate_models(models, X_train, y_train)
    best_name = cv_results.index[0]
    best_model = models[best_name].fit(X_train, y_train)
    return best_name, best_model, cv_results, models


def build_model():
    """Train the final model the same way `main` does, without writing reports."""
    X, y = load_dataset()
    X_train, _, y_train, _ = split(X, y)
    return train_best_model(X_train, y_train)[1]


def main(model_path: Path = MODEL_PATH, reports_dir: Path = REPORTS_DIR) -> dict:
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset()
    X_train, X_test, y_train, y_test = split(X, y)
    print(f"Training on {len(X_train)} passengers, testing on {len(X_test)}")

    best_name, best_model, cv_results, models = train_best_model(X_train, y_train)
    print("\nCross-validation on the training set (5 folds):")
    print(cv_results[["accuracy_mean", "roc_auc_mean", "f1_mean"]].round(3).to_string())

    for model in models.values():
        if not hasattr(model, "classes_"):
            model.fit(X_train, y_train)
    test_results = {name: holdout_metrics(model, X_test, y_test) for name, model in models.items()}
    print(f"\nBest model: {best_name}")
    print("Held-out test set:", {k: round(v, 3) for k, v in test_results[best_name].items()})

    importance = feature_importance(best_model, X_test, y_test)
    plot_confusion_matrix(best_model, X_test, y_test, figures_dir / "confusion_matrix.png")
    plot_roc_curves(models, X_test, y_test, figures_dir / "roc_curves.png")
    plot_feature_importance(importance, figures_dir / "feature_importance.png")

    joblib.dump(best_model, model_path)

    report = {
        "best_model": best_name,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "cross_validation": cv_results.round(4).reset_index().to_dict(orient="records"),
        "test": {name: {k: round(v, 4) for k, v in m.items()} for name, m in test_results.items()},
        "feature_importance": importance.sort_values(ascending=False).round(4).to_dict(),
    }
    (reports_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved model to {model_path.relative_to(PROJECT_ROOT)} and report to reports/")
    return report


if __name__ == "__main__":
    main()
